import csv
import shutil
import signal
import subprocess
import sys

import numpy as np
import pytest
from conftest import FRAMES

from soccer_vision import cli
from soccer_vision.clips import cut_clips
from soccer_vision.draw import Writer, draw, team_colours
from soccer_vision.match import assemble
from soccer_vision.spot import Hit
from soccer_vision.store import open_result, read_info, save
from soccer_vision.track import People
from soccer_vision.video import open_clip


@pytest.fixture
def result(clip, fits, squad, tmp_path):
    ball = {n: np.array([[320.0, 300, 0.8]]) for n in range(FRAMES)}  # at the first red player's feet
    match = assemble(clip, squad, [], ball, fits, [Hit(2.0, "pass", 0.9), Hit(6.0, "shot", 0.6)])
    save(match, "match.mp4", tmp_path, ["a note"])
    return tmp_path


def test_saved_numbers(result):
    db = open_result(result)
    info = read_info(db)
    assert info["frames"] == FRAMES
    assert info["frames_at_ball"] == {"A": FRAMES, "B": 0}
    assert db.execute("SELECT count(*) FROM positions").fetchone()[0] == 14 * FRAMES
    roles = dict(db.execute("SELECT role, count(*) FROM players GROUP BY role").fetchall())
    assert roles == {"player": 12, "goalkeeper": 1, "referee": 1}
    event = db.execute("SELECT * FROM events ORDER BY time").fetchone()
    holder = db.execute("SELECT player FROM ball WHERE frame = 50").fetchone()[0]
    assert (event["event"], event["team"], event["player"]) == ("pass", "A", holder)


def test_show_and_events(result, capsys):
    assert cli.main(["show", str(result)]) == 0
    out = capsys.readouterr().out
    assert "1 pass" in out
    assert "a note" in out
    assert "at the ball in 200 of 200 frames (100%)" in out
    assert ["Events", "1", "pass", "A", "1", "B", "0"] in [line.split() for line in out.splitlines()]
    assert ["1", "shot", "A", "0", "B", "1"] in [line.split() for line in out.splitlines()]
    assert cli.main(["events", str(result), "--type", "shot"]) == 0
    assert capsys.readouterr().out.startswith("00:06.0  shot")
    # the shot is in front of the goal of A, so it is one of B
    for team, event in ("A", "pass"), ("B", "shot"):
        assert cli.main(["events", str(result), "--team", team]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert [line.split()[1] for line in lines] == [event]
    assert cli.main(["events", str(result), "--type", "header"]) == 0
    assert capsys.readouterr() == ("", "no such events\n")


def test_the_events_of_one_shirt_number(squad, clip, fits, tmp_path, capsys):
    ball = {n: np.array([[416.0, 460, 0.8]]) for n in range(FRAMES)}  # at the feet of track 2
    read = np.where((squad.track == 2)[:, None], [23, 0.9], 0)
    save(assemble(clip, squad, [], ball, fits, [Hit(2.0, "pass", 0.9), Hit(6.0, "shot", 0.6)], read=read), "x", tmp_path, [])
    assert cli.main(["show", str(tmp_path)]) == 0
    assert "numbers read: 23\n" in capsys.readouterr().out
    assert cli.main(["events", str(tmp_path), "--number", "23"]) == 0
    out, told = capsys.readouterr()
    lines = out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("00:02.0  pass") and " #23 " in lines[0]
    missing = "1 of the 2 events to choose from have no shirt number, so some can be missing\n"
    assert told == missing
    assert cli.main(["events", str(tmp_path), "--number", "5"]) == 0
    assert capsys.readouterr() == ("", "no such events\n" + missing)
    assert cli.main(["events", str(tmp_path), "--number", "5", "--type", "pass"]) == 0
    assert capsys.readouterr() == ("", "no such events\n")  # the only pass has a number


def test_export(result):
    assert cli.main(["export", str(result)]) == 0
    with open(result / "csv" / "events.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["event"] for r in rows] == ["pass", "shot"]
    assert len(list((result / "csv").iterdir())) == 5


def test_plain_errors(tmp_path, capsys):
    assert cli.main(["show", str(tmp_path)]) == 1
    assert "run `soccer-vision analyze` first" in capsys.readouterr().err
    assert cli.main(["analyze", str(tmp_path / "no.mp4"), "-o", str(tmp_path / "out")]) == 1
    assert "No such file" in capsys.readouterr().err


def test_never_writes_over_its_own_input(tmp_path, capsys):
    (tmp_path / "annotated.mp4").write_bytes(b"x")
    assert cli.main(["analyze", str(tmp_path / "annotated.mp4"), "-o", str(tmp_path)]) == 1
    assert "would be overwritten" in capsys.readouterr().err
    assert (tmp_path / "annotated.mp4").read_bytes() == b"x"


def test_reading_a_result_does_not_load_torch():
    code = "import sys, soccer_vision.cli as c; c.parser(); import soccer_vision.store; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_annotated_video_has_every_frame(video, squad, fits, tmp_path):
    clip = open_clip(video)
    keep = squad.frame < clip.stop
    seen = squad.__class__(*(getattr(squad, f)[keep] for f in squad.__dataclass_fields__))
    seen.box = seen.box / 6
    match = assemble(clip, seen, [50], {n: np.array([[160.0, 100, 0.8]]) for n in range(75)}, {}, [])
    draw(match, tmp_path / "annotated.mp4")
    drawn = open_clip(tmp_path / "annotated.mp4")
    assert (drawn.width, drawn.height, drawn.stop) == (320, 180, 75)
    before, after = (next(iter(c.frames()))[1].astype(int) for c in (clip, drawn))
    assert np.abs(before - after).max() > 100


@pytest.mark.parametrize("seconds, shown", [(0, "00:00.0"), (59.94, "00:59.9"), (59.96, "01:00.0"), (3599.97, "60:00.0")])
def test_clock(seconds, shown):
    assert cli.clock(seconds) == shown


@pytest.mark.parametrize("content", [b"", b"no database", b"SQLite format 3\x00 and then cut off"])
def test_damaged_results_give_a_message(tmp_path, capsys, content):
    (tmp_path / "match.db").write_bytes(content)
    for command in ("show", "events", "export"):
        assert cli.main([command, str(tmp_path)]) == 1
        assert "could not be read" in capsys.readouterr().err


def test_dull_shirts_are_drawn_in_clear_colours(squad, clip, fits):
    match = assemble(clip, squad, [], {}, fits, [])
    match.colours = np.array([[118.0, 118, 135], [138, 128, 107]])  # green and blue as a camera saw them
    (green, blue) = np.array(team_colours(match), int)
    assert np.abs(green - blue).max() > 100
    assert green.argmax() == 1 and blue.argmax() == 0
    match.colours = np.array([[20.0, 128, 126], [230, 127, 129]])  # black and white stay that
    assert [max(c) - min(c) < 12 for c in team_colours(match)] == [True, True]


def test_the_number_on_the_shirt_is_drawn(video, squad, fits, tmp_path, monkeypatch):
    clip, said = open_clip(video), []
    monkeypatch.setattr("soccer_vision.draw._text", lambda image, text, *_: said.append(text))
    rows = People(*(getattr(squad, f)[squad.frame < 75] for f in squad.__dataclass_fields__))
    read = np.where((rows.track == 2)[:, None], [23, 0.9], 0)
    ball = {n: np.array([[416.0, 460, 0.8]]) for n in range(75)}
    match = assemble(clip, rows, [], ball, fits, [Hit(1.0, "pass", 0.9)], read=read)
    who = int(np.flatnonzero(match.shirt)[0])
    draw(match, tmp_path / "a.mp4")
    assert said.count(f"A{who} #23") == 75 and f"pass A{who} #23" in said
    assert sum("#" in text for text in set(said)) == 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_annotated_video_has_the_sound_of_its_part(video, tmp_path):
    """Silence, then a tone after 2 seconds. The part starts at 1 second, so there the tone comes after 1."""
    film = tmp_path / "film.mkv"
    tone = "aevalsrc=if(gte(t\\,2)\\,sin(2000*t)\\,0):d=3"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "lavfi", "-i", tone, "-c:v", "copy", str(film)], check=True)
    for source, sounds in (film, True), (video, False):
        clip, drawn = open_clip(source, 1), tmp_path / "annotated.mp4"
        draw(assemble(clip, People(*(np.zeros((0, *shape)) for shape in [(), (), (4,), (), (), (3,)])), [], {}, {}, []), drawn)
        assert open_clip(drawn).stop == 50
        command = ["ffmpeg", "-v", "error", "-i", str(drawn), "-map", "0:a?", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
        if not sounds:
            assert subprocess.run(command, capture_output=True).returncode  # no sound in it
            continue
        heard = np.frombuffer(subprocess.run(command, capture_output=True, check=True).stdout, np.int16)
        assert abs(np.flatnonzero(np.abs(heard.astype(int)) > 3000)[0] / 8000 - 1) < 0.05


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("kind", ["mp4", "ts"])
@pytest.mark.parametrize("start", [0, 1, 3])
def test_sound_that_starts_after_the_picture(tmp_path, kind, start):
    """A beep in the fourth second. In a recording from TV it came as much too early as the sound started late."""
    film = tmp_path / f"film.{kind}"
    beep = "aevalsrc='if(between(t,2,2.2),0.8*sin(6283*t),0)':d=6:s=48000"
    pictures = ["-f", "lavfi", "-i", "color=s=160x96:r=25:d=8", "-itsoffset", "2", "-f", "lavfi", "-i", beep]
    subprocess.run(["ffmpeg", "-v", "error", *pictures, "-pix_fmt", "yuv420p", film], check=True)
    clip = open_clip(film, start, 5)
    nobody = People(*(np.zeros((0, *shape)) for shape in [(), (), (4,), (), (), (3,)]))
    draw(assemble(clip, nobody, [], {}, {}, []), tmp_path / "drawn.mp4")
    played = ["-af", "aresample=async=1:first_pts=0", "-ac", "1", "-f", "f32le", "-"]  # with the silence before it
    sound = subprocess.run(["ffmpeg", "-v", "error", "-i", tmp_path / "drawn.mp4", *played], capture_output=True, check=True).stdout
    sound = np.abs(np.frombuffer(sound, np.float32))
    assert abs(np.argmax(sound > 0.3) / 48000 - (4 - start)) < 0.1
    assert abs(len(sound) / 48000 - 5) < 0.1
    draw(assemble(open_clip(film, 0, 1.5), nobody, [], {}, {}, []), tmp_path / "drawn.mp4")  # before there is any sound
    assert open_clip(tmp_path / "drawn.mp4").stop == 38


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("start", [0, 12, 20])
def test_sound_that_starts_long_after_the_picture(tmp_path, start):
    """Sound from second 14 on, with a beep in second 22. ffmpeg does not look that far for it by itself."""
    film = tmp_path / "film.ts"
    beep = "aevalsrc='if(between(t,8,8.2),0.8*sin(6283*t),0)':d=12:s=48000"
    pictures = ["-f", "lavfi", "-i", "testsrc=s=640x360:r=25:d=26", "-itsoffset", "14", "-f", "lavfi", "-i", beep]
    subprocess.run(["ffmpeg", "-v", "error", *pictures, "-pix_fmt", "yuv420p", "-preset", "ultrafast", film], check=True)
    nobody = People(*(np.zeros((0, *shape)) for shape in [(), (), (4,), (), (), (3,)]))
    draw(assemble(open_clip(film, start), nobody, [], {}, {}, []), tmp_path / "drawn.mp4")
    played = ["-af", "aresample=async=1:first_pts=0", "-ac", "1", "-f", "f32le", "-"]  # with the silence before it
    sound = subprocess.run(["ffmpeg", "-v", "error", "-i", tmp_path / "drawn.mp4", *played], capture_output=True, check=True).stdout
    assert abs(np.argmax(np.abs(np.frombuffer(sound, np.float32)) > 0.3) / 48000 - (22 - start)) < 0.1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_sound_that_cannot_be_written_is_left_out(video, tmp_path):
    film = tmp_path / "film.mov"
    command = ["ffmpeg", "-v", "error", "-i", str(video), "-f", "lavfi", "-i", "anullsrc=cl=mono:d=3"]
    subprocess.run([*command, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "pcm_s16le", "-ac", "16", str(film)], check=True)
    draw(assemble(open_clip(film), People(*(np.zeros((0, *shape)) for shape in [(), (), (4,), (), (), (3,)])), [], {}, {}, []), tmp_path / "a.mp4")
    assert open_clip(tmp_path / "a.mp4").stop == 75
    event = {"time": 1.0, "team": "A", "player": 1, "event": "pass"}
    assert len(list(cut_clips(film, (320, 180), [event], tmp_path / "clips", 1, 1))) == 1


def test_ctrl_c_gives_a_message(result, video, monkeypatch, capsys):
    def stopped(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr("soccer_vision.store.open_result", stopped)
    assert cli.main(["events", str(result)]) == 130
    assert capsys.readouterr().err == "soccer-vision: stopped\n"
    monkeypatch.setattr("soccer_vision.analyze.analyze", stopped)
    assert cli.main(["analyze", str(video), "-o", str(result)]) == 130
    assert "same command goes on" in capsys.readouterr().err


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_ctrl_c_while_drawing_also_reaches_ffmpeg(video, tmp_path, monkeypatch):
    def write(self, image):
        self.process.send_signal(signal.SIGINT)
        self.process.wait()
        raise KeyboardInterrupt

    monkeypatch.setattr("soccer_vision.draw.Writer.write", write)
    nobody = People(*(np.zeros((0, *shape)) for shape in [(), (), (4,), (), (), (3,)]))
    with pytest.raises(KeyboardInterrupt):
        draw(assemble(open_clip(video), nobody, [], {}, {}, []), tmp_path / "a.mp4")
    assert not list(tmp_path.glob("*a.mp4"))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_drawing_that_fails_leaves_nothing_behind(video, tmp_path, monkeypatch):
    write = Writer.write

    def broken(self, image):
        self.process.kill()  # as on a full disk
        self.process.wait()
        write(self, image)

    monkeypatch.setattr(Writer, "write", broken)
    nobody = People(*(np.zeros((0, *shape)) for shape in [(), (), (4,), (), (), (3,)]))
    with pytest.raises(RuntimeError, match="ffmpeg could not write"):
        draw(assemble(open_clip(video), nobody, [], {}, {}, []), tmp_path / "a.mp4")
    assert not list(tmp_path.glob("*a.mp4"))
