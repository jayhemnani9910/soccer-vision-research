import cv2
import numpy as np
import pytest

from soccer_vision.track import CutFinder
from soccer_vision.video import ahead, is_link, open_clip, with_progress


def test_reads_every_frame_with_file_frame_numbers(video):
    clip = open_clip(video, start_s=1)
    assert [n for n, _ in clip.frames()] == list(range(25, 75))
    assert [n for n, _ in clip.frames(every=20)] == [25, 45, 65]


def test_duration_and_end_of_file(video):
    assert open_clip(video, 1, 0.4).numbers == range(25, 35)
    assert open_clip(video, 2, 99).stop == 75
    with pytest.raises(ValueError, match="3.0 s long"):
        open_clip(video, start_s=5)


def test_fast_video_is_read_at_every_second_frame(tmp_path):
    path = tmp_path / "fast.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 50, (64, 64))
    for _ in range(20):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    clip = open_clip(path)
    assert clip.rate == 25
    assert [n for n, _ in clip.frames()] == list(range(0, 20, 2))


def test_not_a_video(tmp_path):
    (tmp_path / "x.mp4").write_text("hello")
    with pytest.raises(ValueError, match="Cannot open"):
        open_clip(tmp_path / "x.mp4")


def test_finds_the_one_cut(video):
    is_cut = CutFinder()
    assert [n for n, image in open_clip(video).frames() if is_cut(image)] == [50]


def test_is_link():
    assert is_link("https://youtu.be/abc")
    assert not is_link("match.mp4")


def test_progress_says_how_far_along(video, capsys):
    clip = open_clip(video, start_s=1)
    assert len(list(with_progress(clip.frames(), clip, every_s=0))) == 50
    lines = capsys.readouterr().out.splitlines()
    assert lines[24].startswith("  50%, about 0 min left")
    assert lines[-1].startswith("  100%")


def test_a_pan_is_not_a_cut():
    wide = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (180, 900, 3), np.uint8), (0, 0), 6)
    wide = cv2.normalize(wide, None, 0, 255, cv2.NORM_MINMAX)
    is_cut = CutFinder()
    assert not any(is_cut(wide[:, x : x + 320]) for x in range(0, 500, 10))
    assert is_cut(wide[::-1, :320])


def test_ahead_keeps_order_passes_errors_and_can_be_left():
    assert list(ahead(iter(range(100)), 3)) == list(range(100))

    def broken():
        yield 1
        raise ValueError("bad frame")

    with pytest.raises(ValueError, match="bad frame"):
        list(ahead(broken()))
    items = ahead(iter(range(100)), 2)
    assert next(items) == 0
    items.close()  # must not hang on the full queue
