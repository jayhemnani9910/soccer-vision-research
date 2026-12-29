import contextlib
import hashlib
import http.client
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from soccer_vision import analyze, weights
from soccer_vision.analyze import Steps
from soccer_vision.cli import main
from soccer_vision.detect import FrameBoxes
from soccer_vision.draw import draw
from soccer_vision.pick import Seen
from soccer_vision.store import alone, fcntl, open_result, read_info
from soccer_vision.track import Tracker
from soccer_vision.video import open_clip


def test_finished_step_is_not_run_again(video, tmp_path, monkeypatch):
    runs = []
    work = lambda: runs.append(1) or len(runs)  # noqa: E731
    assert Steps(tmp_path / "s", open_clip(video)).run("pitch", work) == 1
    assert Steps(tmp_path / "s", open_clip(video)).run("pitch", work) == 1
    monkeypatch.setattr(analyze, "_code_hash", lambda step: "newer code")
    assert Steps(tmp_path / "s", open_clip(video)).run("pitch", work) == 2
    # another part of the video is other work
    assert Steps(tmp_path / "s", open_clip(video, 1)).run("pitch", work) == 3


def test_what_was_made_from_other_people_is_not_used_again(video, tmp_path):
    """A finished run, then one with other settings that is stopped early, then the first again: it finds people afresh, and
    not always the very same boxes."""
    normal, quick = (Steps(tmp_path, open_clip(video), quick=q) for q in (False, True))
    for name in ("people and ball", "which one is the ball", "pitch", "shirt numbers", "events"):
        normal.run(name, lambda: "first")
    quick.run("people and ball", lambda: "quick")
    for name in ("people and ball", "which one is the ball", "shirt numbers"):
        assert normal.run(name, lambda: "second") == "second"
    for name in ("pitch", "events"):  # these only look at the video
        assert normal.run(name, lambda: "second") == "first"


def test_result_of_fewer_models_is_not_kept_for_all(video, tmp_path):
    clip = open_clip(video)
    assert Steps(tmp_path / "s", clip, ("small-ball",)).run("pitch", lambda: "less") == "less"
    assert Steps(tmp_path / "s", clip).run("pitch", lambda: "all") == "all"


def test_broken_step_file_is_done_again(video, tmp_path):
    steps = Steps(tmp_path / "s", open_clip(video))
    (tmp_path / "s" / "pitch.pkl").write_bytes(b"\x80")
    assert steps.run("pitch", lambda: 7) == 7


def test_model_file_must_match_its_hash(monkeypatch, tmp_path):
    monkeypatch.setenv("SOCCER_VISION_CACHE", str(tmp_path))
    good = hashlib.sha256(b"good").hexdigest()
    monkeypatch.setitem(weights.WEIGHTS, "x", weights.Weight("x.pt", "http://localhost:9", good, "", "the author"))
    with pytest.raises(RuntimeError, match="Could not download x.pt"):
        weights.fetch("x")
    page = tmp_path / "page.html"
    page.write_text("quota exceeded")
    monkeypatch.setitem(weights.WEIGHTS, "x", weights.Weight("x.pt", page.as_uri(), good, "", "the author"))
    with pytest.raises(weights.DownloadError, match="did not give the expected x.pt"):
        weights.fetch("x")
    assert [p.name for p in tmp_path.iterdir()] == ["page.html"]  # so the next run tries again
    (tmp_path / "x.pt").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="not the expected file"):
        weights.fetch("x")
    (tmp_path / "x.pt").write_bytes(b"good")
    assert weights.fetch("x") == tmp_path / "x.pt"


class Watched(Tracker):
    """Remembers the frames that were checked for a cut."""

    def starts_shot(self, n, image):
        self.shown = [*getattr(self, "shown", []), n]
        return super().starts_shot(n, image)

    def people(self):
        Watched.last = self.shown
        return super().people()


def test_a_long_video_goes_on_where_it_was_saved(tmp_path, monkeypatch):
    """Stopped in the middle of a shot while the camera swings: the next run ends with the same result."""
    dots = np.random.default_rng(0).integers(0, 255, (45, 160, 3), np.uint8).repeat(8, 0).repeat(8, 1)
    writer = cv2.VideoWriter(str(tmp_path / "pan.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    for n in range(75):
        writer.write(dots[:, 8 * n : 8 * n + 640])
    writer.release()
    clip, groups = open_clip(tmp_path / "pan.mp4"), []

    def detector(images, moves, stop=False):
        groups.append(len(images))
        if stop and len(groups) > 20:
            raise KeyboardInterrupt
        box = np.array([[300.0, 100, 340, 200]])
        ball = np.zeros((0, 5))
        return [FrameBoxes(box, np.array([0.9]), np.array([0]), np.zeros((0, 3)), Seen(ball, box, move)) for move in moves]

    def start(folder, stop=False):
        groups.clear()
        return analyze._follow(clip, lambda images, moves: detector(images, moves, stop), Steps(tmp_path / folder, clip))

    monkeypatch.setattr(analyze, "Tracker", Watched)
    monkeypatch.setattr(analyze, "SAVE_EVERY_S", 0.8)
    monkeypatch.setattr(analyze, "find_ball_colour", lambda clip, detector: None)
    whole = start("a")
    with pytest.raises(KeyboardInterrupt):
        start("b", stop=True)
    again = start("b")
    assert sum(groups) == 75 - 42  # saved at 21 and 42: after 0.8 s, and only between groups of three
    assert again[1] == whole[1] == []
    assert Watched.last == list(range(75))  # none twice
    assert again[2].keys() == whole[2].keys()
    for n in whole[2]:
        assert np.array_equal(again[2][n].motion, whole[2][n].motion)
    assert abs(whole[2][42].motion[0, 2] + 8) < 0.5
    for field in ("frame", "track", "box"):
        assert np.array_equal(getattr(again[0], field), getattr(whole[0], field))


@pytest.mark.parametrize("size, quick, looks, said", [((640, 360), False, 50, []), ((640, 360), True, 25, ["Quick"]), ((640, 168), False, 50, ["wide"])])
def test_the_result_says_what_to_beware_of(tmp_path, monkeypatch, size, quick, looks, said):
    monkeypatch.chdir(tmp_path)
    writer = cv2.VideoWriter(str(tmp_path / "in.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for _ in range(50):
        writer.write(np.zeros((size[1], size[0], 3), np.uint8))
    writer.release()
    (tmp_path / "in.mp4").rename("derby-2:1.mp4")  # to ffmpeg this looks like a web address
    seen, used = [], {}

    def detector(images, moves):
        seen.extend(images)
        boxes = np.array([[300.0, 50, 340, 150]])
        return [FrameBoxes(boxes, np.array([0.9]), np.array([0]), np.zeros((0, 3)), Seen(np.zeros((0, 5)), boxes, m)) for m in moves]

    monkeypatch.setattr(analyze, "fetch", lambda name: None)
    monkeypatch.setattr(analyze, "find_ball_colour", lambda clip, detector: None)
    monkeypatch.setattr(analyze, "Detector", lambda device, without, fast: used.update(without=without) or detector)
    monkeypatch.setattr(analyze, "NumberReader", lambda device: lambda looks: np.zeros((len(looks), 100)))
    monkeypatch.setattr(analyze, "PitchFinder", lambda device, fast: None)
    monkeypatch.setattr(analyze, "find_pitch", lambda clip, finder: {})
    monkeypatch.setattr(analyze, "Spotter", lambda device, hop, fast: lambda clip: [])
    match, saved = analyze.analyze("derby-2:1.mp4", Path("out-2:1"), device="cpu", quick=quick)
    draw(match, saved.with_name("annotated.mp4"))
    assert open_clip(saved.with_name("annotated.mp4")).stop == looks
    info = read_info(open_result(saved))
    notes = info["notes"]
    assert ("ball-heatmap" in info["models"]) != quick and "detector" in info["models"]
    assert len(seen) == looks
    assert used["without"] == (("ball-heatmap",) if quick else ())
    assert [word for word in ("Quick", "wide") if any(word in note for note in notes)] == said


@pytest.fixture
def no_models(monkeypatch):
    """An analysis that finds nothing, but goes all the way."""
    def missing(*_, **__):
        raise weights.DownloadError("no network")

    def detector(images, moves):
        return [FrameBoxes(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), np.zeros((0, 3)), Seen(np.zeros((0, 5)), np.zeros((0, 4)), m)) for m in moves]

    for name, work in {
        "fetch": missing, "NumberReader": missing, "Spotter": missing, "Detector": lambda *_: detector,
        "find_ball_colour": lambda *_: None, "PitchFinder": lambda *_: None, "find_pitch": lambda *_: {},
    }.items():
        monkeypatch.setattr(analyze, name, work)


def test_a_model_that_cannot_be_fetched_is_done_without(video, tmp_path, no_models):
    _, saved = analyze.analyze(str(video), tmp_path / "out", device="cpu")
    info = read_info(open_result(saved))
    assert sum("no network" in note for note in info["notes"]) == 4
    assert info["models"].keys() == {"detector", "pitch-points", "pitch-lines"}


@pytest.mark.parametrize("name", ["annotated.mp4", "csv/events.csv"])
def test_files_that_are_not_ours_are_left_alone(video, tmp_path, no_models, capsys, name):
    out = tmp_path / "out"
    file = out / name
    file.parent.mkdir(parents=True)
    file.write_text("mine")
    command = ["analyze", str(video), "-o", str(out), "--no-video", "--device", "cpu"]
    assert main(command) == 1
    assert "use another output folder" in capsys.readouterr().err
    assert file.read_text() == "mine" and not (out / "match.db").exists()
    file.unlink()
    assert main(command) == 0
    file.write_text("of that result")
    assert main(command) == 0
    assert not file.exists()


@pytest.mark.parametrize("table", ["CREATE TABLE roster (name)", "CREATE TABLE info AS SELECT 'size' AS key, 3 AS value"])
def test_a_database_of_another_program_is_left_alone(video, tmp_path, no_models, capsys, table):
    with sqlite3.connect(tmp_path / "match.db") as db:
        db.execute(table)
    (tmp_path / "annotated.mp4").write_text("mine")
    before = (tmp_path / "match.db").read_bytes()
    assert main(["analyze", str(video), "-o", str(tmp_path), "--no-video", "--device", "cpu"]) == 1
    assert "use another output folder" in capsys.readouterr().err
    assert (tmp_path / "match.db").read_bytes() == before and (tmp_path / "annotated.mp4").read_text() == "mine"


@pytest.mark.skipif(fcntl is None, reason="cannot lock here")
def test_no_export_while_a_new_result_is_made(video, tmp_path, no_models, capsys):
    analyze.analyze(str(video), tmp_path, device="cpu")
    with alone(tmp_path):
        for more in [], ["-o", str(tmp_path / "x" / ".." / "csv")]:
            assert main(["export", str(tmp_path), *more]) == 1
            assert "Another run is writing" in capsys.readouterr().err
        assert main(["export", str(tmp_path), "-o", str(tmp_path / "other")]) == 0
    assert main(["export", str(tmp_path)]) == 0


@pytest.mark.skipif(fcntl is None, reason="cannot lock here")
def test_two_exports_into_one_folder(video, tmp_path, no_models, capsys):
    analyze.analyze(str(video), tmp_path / "out", device="cpu")
    with alone(tmp_path / "tables"):
        assert main(["export", str(tmp_path / "out"), "-o", str(tmp_path / "tables")]) == 1
    assert "Another run is writing" in capsys.readouterr().err
    assert main(["export", str(tmp_path / "out"), "-o", str(tmp_path / "out")]) == 0


def test_an_export_without_a_result_says_so(tmp_path, capsys):
    with alone(tmp_path):
        assert main(["export", str(tmp_path)]) == 1
    assert main(["export", str(tmp_path / "typo")]) == 1
    assert capsys.readouterr().err.count("No analysis at") == 2
    assert not list(tmp_path.iterdir())


def test_an_export_is_of_the_result_that_is_there_when_it_starts(video, tmp_path, no_models, monkeypatch):
    """A new result can come while it waits for the folder."""
    analyze.analyze(str(video), tmp_path, device="cpu")

    @contextlib.contextmanager
    def slowly(folder):
        with sqlite3.connect(tmp_path / "new.db") as db:
            sqlite3.connect(tmp_path / "match.db").backup(db)
            db.execute("INSERT INTO cuts VALUES (12345, 1)")
        (tmp_path / "new.db").replace(tmp_path / "match.db")
        yield

    monkeypatch.setattr("soccer_vision.store.alone", slowly)
    assert main(["export", str(tmp_path)]) == 0
    assert "12345" in (tmp_path / "csv" / "cuts.csv").read_text()


def test_a_broken_download_leaves_nothing_behind(monkeypatch, tmp_path):
    class Cut:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, size):
            raise http.client.IncompleteRead(b"half")

    monkeypatch.setenv("SOCCER_VISION_CACHE", str(tmp_path))
    monkeypatch.setattr(weights.urllib.request, "urlopen", lambda *_, **__: Cut())
    with pytest.raises(weights.DownloadError, match="Could not download"):
        weights.fetch("small-ball")
    assert not list(tmp_path.iterdir())


def test_a_stopped_download_leaves_nothing_behind(monkeypatch, tmp_path):
    def stopped(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setenv("SOCCER_VISION_CACHE", str(tmp_path / "models"))
    (tmp_path / "file").write_bytes(b"half")
    monkeypatch.setattr(weights.urllib.request, "urlopen", lambda *_, **__: open(tmp_path / "file", "rb"))
    monkeypatch.setattr(weights, "_sha256", stopped)
    with pytest.raises(KeyboardInterrupt):
        weights.fetch("small-ball")
    assert not list((tmp_path / "models").iterdir())


def test_two_runs_into_one_folder(tmp_path):
    with alone(tmp_path / "out"):
        with pytest.raises(ValueError, match="Another run is writing"):
            with alone(tmp_path / "out"):
                pass
    with alone(tmp_path / "out"):  # free again
        pass


def test_quick_and_normal_do_not_share_a_step(video, tmp_path):
    clip = open_clip(video)
    assert Steps(tmp_path / "s", clip, quick=True).run("events", lambda: "quick") == "quick"
    assert Steps(tmp_path / "s", clip).run("events", lambda: "normal") == "normal"


def test_a_mistyped_name_leaves_no_folder(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "typo.mp4"), "-o", str(tmp_path / "out")]) == 1
    assert "No such file" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_a_drive_that_cannot_lock(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")

    def refuse(*_):
        raise OSError(37, "No locks available")

    monkeypatch.setattr(fcntl, "flock", refuse)
    with alone(tmp_path / "out"):
        pass
