import hashlib

import numpy as np
import pytest

from soccer_vision import analyze, weights
from soccer_vision.analyze import Steps
from soccer_vision.detect import FrameBoxes
from soccer_vision.pick import Seen
from soccer_vision.track import CutFinder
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


def test_a_long_video_goes_on_where_it_was_saved(video, tmp_path, monkeypatch):
    """Saved in the middle of a shot too: the next run starts there and ends with the same result."""
    clip, seen = open_clip(video), []

    def detector(images):
        nothing = Seen(np.zeros((0, 5)), np.zeros((0, 4)), np.eye(3))
        one = FrameBoxes(np.array([[10.0, 10, 40, 90]]), np.array([0.9]), np.array([0]), np.array([[5.0, 5, 0.5]]), nothing)
        return [one for _ in images]

    def frames(clip, detector, stop_at=None):
        for n, image in clip.frames():
            if n == stop_at:
                raise KeyboardInterrupt
            seen.append(n)
            yield n, image, detector([image])[0]

    monkeypatch.setattr(analyze, "SAVE_EVERY_S", 0.8)
    monkeypatch.setattr(analyze, "find_ball_colour", lambda clip, detector: None)
    monkeypatch.setattr(CutFinder, "__call__", lambda self, image: seen[-1] == 25 and len(seen) > 1)
    monkeypatch.setattr(analyze, "ahead", lambda items: items)
    monkeypatch.setattr(analyze, "detect", frames)
    whole = analyze._follow(clip, detector, Steps(tmp_path / "a", clip))
    monkeypatch.setattr(analyze, "detect", lambda c, d: frames(c, d, stop_at=60))
    with pytest.raises(KeyboardInterrupt):
        analyze._follow(clip, detector, Steps(tmp_path / "b", clip))
    seen.clear()
    monkeypatch.setattr(analyze, "detect", frames)
    again = analyze._follow(clip, detector, Steps(tmp_path / "b", clip))
    assert seen[0] == 40
    assert again[1] == whole[1] == [25]
    assert again[2].keys() == whole[2].keys()
    for field in ("frame", "track", "box"):
        assert np.array_equal(getattr(again[0], field), getattr(whole[0], field))
