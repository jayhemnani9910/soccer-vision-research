import json
import shutil
import sqlite3
import subprocess

import cv2
import numpy as np
import pytest
from test_store import result  # noqa: F401

from soccer_vision import cli
from soccer_vision.store import alone, fcntl


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


@pytest.fixture
def filmed(result, tmp_path):  # noqa: F811
    """The made-up match with a real video of 8 seconds, brighter in every frame, with sound."""
    writer = cv2.VideoWriter(str(tmp_path / "silent.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for n in range(200):
        writer.write(np.full((180, 320, 3), 20 + n, np.uint8))
    writer.release()
    ffmpeg("-i", tmp_path / "silent.mp4", "-f", "lavfi", "-i", "sine=d=8", "-c:v", "copy", tmp_path / "film.mp4")
    with sqlite3.connect(result / "match.db") as db:
        db.execute("UPDATE info SET value = ? WHERE key = 'video'", [json.dumps(str(tmp_path / "film.mp4"))])
        db.execute("UPDATE info SET value = '[320, 180]' WHERE key = 'size'")
    return result


def light(path, frame):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    return cap.read()[1].mean()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_each_event_becomes_a_clip_with_sound(filmed, tmp_path, capsys):
    assert cli.main(["clips", str(filmed), "--before", "3", "--after", "1"]) == 0
    first, second = capsys.readouterr().out.splitlines()
    assert [p.name for p in sorted((filmed / "clips").iterdir())] == [first.split("/")[-1], second.split("/")[-1]]
    assert "000m02.00s-pass-A" in first and "000m06.00s-shot-B" in second
    # the pass comes after 2 seconds, so its clip starts with the video
    for path, frames, at_event, frame in (first, 75, 50, 50), (second, 100, 75, 150):
        cap = cv2.VideoCapture(path)
        assert abs(cap.get(cv2.CAP_PROP_FRAME_COUNT) - frames) <= 1
        assert abs(light(path, at_event) - light(tmp_path / "film.mp4", frame)) < 1.5
        streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", path], capture_output=True, text=True).stdout
        assert "audio" in streams


def test_clips_say_what_is_wrong(result, capsys):  # noqa: F811
    assert cli.main(["clips", str(result)]) == 1
    assert "The video is no longer at match.mp4" in capsys.readouterr().err
    assert cli.main(["clips", str(result), "--before", "-1"]) == 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_clip_is_right_when_the_sound_starts_first(filmed, tmp_path):
    """The picture starts a second after the sound, and events are timed by the picture."""
    late = tmp_path / "late.mkv"
    ffmpeg("-itsoffset", 1, "-i", tmp_path / "silent.mp4", "-f", "lavfi", "-i", "sine=d=9", "-map", "0:v", "-map", "1:a", late)
    with sqlite3.connect(filmed / "match.db") as db:
        db.execute("UPDATE info SET value = ? WHERE key = 'video'", [json.dumps(str(late))])
    assert cli.main(["clips", str(filmed), "--type", "shot", "--before", "2", "--after", "1"]) == 0
    clip = next((filmed / "clips").iterdir())
    assert abs(light(clip, 50) - light(tmp_path / "silent.mp4", 150)) < 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_folder_that_looks_like_a_link(filmed, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["clips", str(filmed), "--type", "shot", "-o", "derby-2:1"]) == 0
    assert len(list((tmp_path / "derby-2:1").iterdir())) == 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_clip_from_a_tv_recording(filmed, tmp_path):
    """There ffmpeg cannot go back to the last full picture: the clip was empty, and nothing was said."""
    recording = tmp_path / "recording.ts"
    ffmpeg("-i", tmp_path / "silent.mp4", "-c:v", "libx264", "-g", 125, "-output_ts_offset", 100, recording)
    with sqlite3.connect(filmed / "match.db") as db:
        db.execute("UPDATE info SET value = ? WHERE key = 'video'", [json.dumps(str(recording))])
    assert cli.main(["clips", str(filmed), "--type", "shot", "--before", "0.5", "--after", "1"]) == 0
    clip = next((filmed / "clips").iterdir())
    assert abs(light(clip, 12) - light(tmp_path / "silent.mp4", 150)) < 3


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_clip_without_a_picture_is_an_error(filmed, tmp_path, capsys):
    recording = tmp_path / "recording.ts"
    source = ["-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=40", "-f", "lavfi", "-i", "sine=d=40"]
    ffmpeg(*source, "-c:v", "libx264", "-g", 2000, "-sc_threshold", 0, "-c:a", "aac", recording)
    with sqlite3.connect(filmed / "match.db") as db:
        db.execute("UPDATE info SET value = ? WHERE key = 'video'", [json.dumps(str(recording))])
        db.execute("UPDATE events SET time = 30 WHERE event = 'shot'")
    assert cli.main(["clips", str(filmed), "--type", "shot", "--before", "0.5", "--after", "1"]) == 1
    assert "could not write" in capsys.readouterr().err
    assert not list((filmed / "clips").iterdir())


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_video_that_was_moved_or_swapped(filmed, tmp_path, capsys):
    film = tmp_path / "film.mp4"
    with sqlite3.connect(filmed / "match.db") as db:
        db.execute("UPDATE info SET value = ? WHERE key = 'bytes'", [json.dumps(film.stat().st_size)])
    moved = film.rename(tmp_path / "moved.mp4")
    assert cli.main(["clips", str(filmed)]) == 1
    assert "say where it is with --video" in capsys.readouterr().err
    assert cli.main(["clips", str(filmed), "--type", "shot", "--video", str(moved)]) == 0
    ffmpeg("-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=8", film)  # another match under the old name
    assert cli.main(["clips", str(filmed)]) == 1
    assert "not the video that was analysed" in capsys.readouterr().err


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_clips_with_the_rings(filmed, tmp_path, capsys):
    """annotated.mp4 starts where the analysis started, here after one second."""
    assert cli.main(["clips", str(filmed), "--drawn"]) == 1
    assert "without --no-video" in capsys.readouterr().err
    with sqlite3.connect(filmed / "match.db") as db:
        db.execute("UPDATE info SET value = '1.0' WHERE key = 'from_s'")
    ffmpeg("-ss", 1, "-i", tmp_path / "film.mp4", filmed / "annotated.mp4")
    assert cli.main(["clips", str(filmed), "--drawn", "--before", "3", "--after", "1"]) == 0
    first, second = capsys.readouterr().out.splitlines()
    assert first.endswith("-drawn.mp4") and "000m02.00s-pass-A" in first
    for path, at_event, frame in (first, 25, 50), (second, 75, 150):
        assert abs(light(path, at_event) - light(tmp_path / "film.mp4", frame)) < 1.5


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("apart, time, before", [(500, 39.52, 1), (500, 39.92, 0.12), (3500, 139.52, 1)])
def test_a_clip_that_would_begin_after_its_event(filmed, tmp_path, apart, time, before):
    """With so many frames between full pictures the clip began at the next one, and nothing was said."""
    recording = tmp_path / "recording.ts"
    source = ["-f", "lavfi", "-i", f"color=black:s=64x36:r=25:d={apart / 25 * 2.2},geq=lum='16+T':cb=128:cr=128"]
    ffmpeg(*source, "-c:v", "libx264", "-g", apart, "-keyint_min", apart, "-sc_threshold", 0, recording)
    with sqlite3.connect(filmed / "match.db") as db:
        db.execute("UPDATE info SET value = ? WHERE key = 'video'", [json.dumps(str(recording))])
        db.execute("UPDATE events SET time = ? WHERE event = 'shot'", [time])
    assert cli.main(["clips", str(filmed), "--type", "shot", "--before", str(before), "--after", "1"]) == 0
    clip = next((filmed / "clips").iterdir())
    assert cv2.VideoCapture(str(clip)).get(cv2.CAP_PROP_FRAME_COUNT) == round((before + 1) * 25)
    whole = cv2.VideoCapture(str(recording))
    pictures = [whole.read()[1].mean() for _ in range(round((time + 1) * 25))]
    assert abs(light(clip, 0) - pictures[round((time - before) * 25)]) < 1.5


@pytest.mark.skipif(not shutil.which("ffmpeg") or fcntl is None, reason="needs ffmpeg and locks")
def test_clips_do_not_mix_with_another_run(filmed, tmp_path, capsys):
    ffmpeg("-i", tmp_path / "film.mp4", filmed / "annotated.mp4")
    with alone(filmed):  # a new analysis, which will replace annotated.mp4
        assert cli.main(["clips", str(filmed), "--drawn"]) == 1
        assert "Another run" in capsys.readouterr().err
        assert cli.main(["clips", str(filmed), "--type", "shot"]) == 0
    with alone(filmed / "clips"):  # other clips, whose unfinished files have the same names
        assert cli.main(["clips", str(filmed), "--type", "shot"]) == 1
        assert "Another run" in capsys.readouterr().err
    assert cli.main(["clips", str(filmed), "--drawn", "--type", "shot", "-o", str(filmed)]) == 0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_the_encoder_is_tried_at_the_size_of_the_video(filmed, monkeypatch):
    """The one on a graphics card has a smallest size, and the video given with --video can have another size."""
    with sqlite3.connect(filmed / "match.db") as db:
        db.execute("UPDATE info SET value = '[1920, 1080]' WHERE key = 'size'")
    tried = []
    monkeypatch.setattr("soccer_vision.clips.encoder", lambda *size: tried.append(size) or ["-c:v", "libx264"])
    assert cli.main(["clips", str(filmed), "--type", "shot"]) == 0
    assert tried == [(320, 180)]


@pytest.mark.skipif(not shutil.which("ffmpeg") or fcntl is None, reason="needs ffmpeg and locks")
def test_no_drawn_clips_while_a_new_result_is_drawn(filmed, capsys):
    """annotated.mp4 is gone at that time, and it is not because of --no-video."""
    with alone(filmed):
        assert cli.main(["clips", str(filmed), "--drawn"]) == 1
    assert "Another run" in capsys.readouterr().err
    assert not (filmed / "clips").exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_clips_of_something_that_is_no_video(filmed, capsys):
    (filmed / "annotated.mp4").write_text("no video")
    assert cli.main(["clips", str(filmed), "--drawn"]) == 1
    assert "as a video" in capsys.readouterr().err


def test_clips_that_cannot_be_cut_leave_no_folder(result):  # noqa: F811
    assert cli.main(["clips", str(result)]) == 1
    assert not (result / "clips").exists()
