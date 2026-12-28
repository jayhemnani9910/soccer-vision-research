import dataclasses
import shutil
import subprocess
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from soccer_vision.track import CutFinder
from soccer_vision.video import ahead, download, is_link, open_clip, with_progress


def test_reads_every_frame_with_file_frame_numbers(video):
    clip = open_clip(video, start_s=1)
    assert [n for n, _ in clip.frames()] == list(range(25, 75))
    assert [n for n, _ in clip.frames(every=20)] == [25, 45, 65]


def test_duration_and_end_of_file(video):
    assert open_clip(video, 1, 0.4).numbers == range(25, 35)
    assert open_clip(video, 2, 99).stop == 75
    with pytest.raises(ValueError, match="3.0 s long"):
        open_clip(video, start_s=5)


@pytest.mark.parametrize("part", [(-1, 2), (float("nan"), 2), (0, 0), (0, -1)])
def test_impossible_parts(video, part):
    with pytest.raises(ValueError, match="must be"):
        open_clip(video, *part)


def test_a_file_that_ends_early_is_an_error(video):
    clip = dataclasses.replace(open_clip(video), stop=200)
    with pytest.raises(ValueError, match="cannot be read past 3.0 s"):
        list(clip.frames())
    # a few frames short is normal
    assert len(list(dataclasses.replace(clip, stop=80).frames())) == 75


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_changing_frame_rate_is_an_error(tmp_path):
    path = tmp_path / "phone.mp4"
    slow_then_fast = "setpts='if(lt(N,20),N/10,2+(N-20)/50)/TB'"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=25:d=6", "-vf", slow_then_fast]
    subprocess.run([*command, "-fps_mode", "vfr", str(path)], check=True)
    with pytest.raises(ValueError, match="frame rate .* changes"):
        list(open_clip(path).frames())


def test_fast_video_is_read_at_every_second_frame(tmp_path):
    path = tmp_path / "fast.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 50, (64, 64))
    for _ in range(20):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    clip = open_clip(path)
    assert clip.rate == 25
    assert [n for n, _ in clip.frames()] == list(range(0, 20, 2))
    assert open_clip(path, rate=12.5).rate == 12.5


def test_not_a_video(tmp_path):
    (tmp_path / "x.mp4").write_text("hello")
    with pytest.raises(ValueError, match="Cannot open"):
        open_clip(tmp_path / "x.mp4")


def test_finds_the_one_cut(video):
    is_cut = CutFinder(25)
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


def test_progress_counts_the_part_that_was_done_before(video, monkeypatch, capsys):
    """A run that goes on at frame 50 of 75: a minute for the first 5 frames means 4 minutes for the other 20."""
    clock = iter(range(0, 6000, 12))
    monkeypatch.setattr("soccer_vision.video.time.monotonic", lambda: next(clock))
    clip = open_clip(video)
    list(with_progress(((n, None) for n in range(50, 75)), clip, every_s=60))
    assert capsys.readouterr().out.splitlines()[0] == "  73%, about 4 min left"


def test_a_pan_is_not_a_cut():
    wide = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (180, 900, 3), np.uint8), (0, 0), 6)
    wide = cv2.normalize(wide, None, 0, 255, cv2.NORM_MINMAX)
    is_cut = CutFinder(25)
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


def test_bad_link_is_a_plain_message(tmp_path):
    with pytest.raises(ValueError, match="Cannot download"):
        download("http://127.0.0.1:9/match.mp4", tmp_path)


@pytest.mark.parametrize("info, message", [
    ({"_type": "playlist", "entries": iter(())}, "not one video"),
    ({"_type": "url", "url": "list"}, "not one video"),
    ({"is_live": True}, "live stream"),
    (None, "not one video"),
])
def test_only_a_single_finished_video_is_downloaded(tmp_path, monkeypatch, info, message):
    import yt_dlp

    class Fake(yt_dlp.YoutubeDL):
        def extract_info(self, url, download=True, **more):
            assert not download, "this would fetch the whole list"
            return {"_type": "playlist"} if url == "list" else info

    monkeypatch.setattr(yt_dlp, "YoutubeDL", Fake)
    with pytest.raises(ValueError, match=message):
        download("https://example.org/x", tmp_path)


def test_a_download_that_breaks_off_is_tried_again(tmp_path, monkeypatch):
    import yt_dlp

    tries = []

    class Fake(yt_dlp.YoutubeDL):
        def extract_info(self, url, download=True, **more):
            tries.append(download)
            if download and len(tries) < 4:
                self._progress_hooks[0]({"status": "downloading"})
                raise yt_dlp.utils.DownloadError("HTTP Error 403: Forbidden")
            return {"id": "x", "title": "goal", "ext": "mp4"}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", Fake)
    monkeypatch.setattr("soccer_vision.video.WAIT_S", 0)
    assert download("https://example.org/x", tmp_path).name == "goal.x.mp4"
    assert tries == [False, True, True, True]
    # the same command again, as after a stop: without the site when the file is there
    (tmp_path / "goal.x.mp4").touch()
    assert download("https://example.org/x", tmp_path) == tmp_path / "goal.x.mp4"
    assert len(tries) == 4
    download("https://example.org/y", tmp_path)
    (tmp_path / "goal.x.mp4").unlink()
    download("https://example.org/y", tmp_path)
    assert len(tries) == 8


def test_a_download_that_never_begins_is_not_tried_again(tmp_path, monkeypatch):
    import yt_dlp

    tries = []

    class Fake(yt_dlp.YoutubeDL):
        def extract_info(self, url, download=True, **more):
            tries.append(download)
            if download:
                raise yt_dlp.utils.DownloadError("HTTP Error 403: Forbidden")
            return {"id": "x", "title": "goal", "ext": "mp4"}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", Fake)
    with pytest.raises(ValueError, match="403"):
        download("https://example.org/x", tmp_path)
    assert tries == [False, True]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_changing_frame_rate_is_noticed_at_once(video, tmp_path, monkeypatch):
    """Phones do this in the dark. It was only noticed on reaching it, maybe an hour into a match."""
    uneven = tmp_path / "uneven.mp4"
    slower = "setpts='if(lt(N,25),N,25+3*(N-25))/25/TB'"
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", slower, "-fps_mode", "vfr", uneven], check=True)
    with pytest.raises(ValueError, match="frame rate"):
        open_clip(uneven)
    assert open_clip(video).stop == 75
    monkeypatch.setattr("soccer_vision.video.shutil.which", lambda _: None)
    clip = open_clip(uneven)  # without ffprobe, only once it gets there
    with pytest.raises(ValueError, match="frame rate"):
        list(clip.frames())


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_sound_longer_than_the_picture_is_noticed_at_once(video, tmp_path):
    """An mkv says how long the longest part is. Reading failed at the end, with all the work done."""
    longer = tmp_path / "longer.mkv"
    command = ["ffmpeg", "-v", "error", "-i", video, "-f", "lavfi", "-i", "sine=d=8", "-c:v", "copy", longer]
    subprocess.run(command, check=True)
    with pytest.raises(ValueError, match="cannot be read past 3.0 s"):
        open_clip(longer)
    assert open_clip(longer, 0, 2).stop == 50


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_going_on_gives_the_same_pictures_when_frames_were_lost(tmp_path):
    path = tmp_path / "lost.mp4"
    lose = "select='not(between(n,40,47))'"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=25:d=6", "-vf", lose, "-fps_mode", "vfr"]
    subprocess.run([*command, str(path)], check=True)
    clip = open_clip(path)
    whole, rest = dict(clip.frames()), dict(clip.frames(first=100))
    assert list(rest) == [n for n in whole if n >= 100]
    assert all(np.array_equal(rest[n], whole[n]) for n in rest)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_an_avi_that_gives_no_time_for_some_frames(tmp_path):
    path = tmp_path / "old.avi"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=20", "-c:v", "mpeg4", "-bf", "2"]
    subprocess.run([*command, str(path)], check=True)
    assert len(list(open_clip(path).frames())) >= 498


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_start_in_a_tv_recording_that_cannot_be_jumped_to(tmp_path):
    path = tmp_path / "tv.ts"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=6", "-c:v", "libx264", "-g", "50"]
    subprocess.run([*command, "-pix_fmt", "yuv420p", str(path)], check=True)
    whole, late = dict(open_clip(path).frames()), dict(open_clip(path, 0.4).frames())
    assert list(late) == [n for n in whole if n >= 10]
    assert all(np.array_equal(late[n], whole[n]) for n in (10, 11, 100))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_video_trimmed_without_encoding_it_again(tmp_path):
    """The file still holds the 5 seconds before the cut, which no player shows."""
    whole, trimmed = tmp_path / "whole.mp4", tmp_path / "trimmed.mp4"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=16", "-c:v", "libx264", "-g", "250"]
    subprocess.run([*command, "-pix_fmt", "yuv420p", str(whole)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "5", "-i", str(whole), "-c", "copy", str(trimmed)], check=True)
    clip = open_clip(trimmed)
    assert abs(clip.stop - 275) <= 2 and abs(len(list(clip.frames())) - 275) <= 2


def test_the_cut_finder_survives_an_opencv_that_writes_into_the_pictures(monkeypatch):
    """OpenCV 5.0 does."""

    def spoil(a, b, window):
        a *= 0
        b *= 0
        return (0, 0), 0.9

    monkeypatch.setattr(cv2, "phaseCorrelate", spoil)
    is_cut = CutFinder(25)
    for light in (40, 200):
        is_cut(np.full((90, 160, 3), light, np.uint8))
    assert is_cut.last.mean() == 200


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("kind", ["ts", "mkv"])
def test_sound_that_starts_long_before_the_picture(tmp_path, kind):
    """These files only say how long the sound and the picture are together."""
    path = tmp_path / f"early.{kind}"
    command = ["ffmpeg", "-v", "error", "-itsoffset", "3", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=6"]
    command += ["-f", "lavfi", "-i", "sine=d=9", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(command, check=True)
    assert len(list(open_clip(path).frames())) == 150


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_start_at_the_second_frame_of_a_tv_recording(tmp_path):
    path = tmp_path / "tv.ts"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=6", "-c:v", "libx264", "-g", "50"]
    subprocess.run([*command, "-pix_fmt", "yuv420p", str(path)], check=True)
    whole, late = dict(open_clip(path).frames()), dict(open_clip(path, 0.04).frames())
    assert np.array_equal(late[1], whole[1]) and np.array_equal(late[100], whole[100])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_start_after_the_frame_rate_changed(video, tmp_path):
    """The part itself is even, but its first frame would be one of another moment."""
    uneven = tmp_path / "uneven.mp4"
    slower = "setpts='if(lt(N,25),3*N,50+N)/25/TB'"
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", slower, "-fps_mode", "vfr", uneven], check=True)
    with pytest.raises(ValueError, match="frame rate"):
        open_clip(uneven, 2.5, 0.8)
    assert open_clip(video, 2, 0.8).start == 50


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_what_is_opened_can_be_read(tmp_path):
    """0.4 s too late at the start and 0.4 s too early further on are 0.8 s to whoever reads from the start on."""
    uneven = tmp_path / "uneven.mp4"
    late = [np.interp(n, [10, 50, 150, 230, 300, 380], [0, 10, 10, -10, -10, 0]) for n in range(400)]
    shift = "+".join(f"eq(N,{n})*{x:.3f}" for n, x in enumerate(late) if x)
    source = ["-f", "lavfi", "-i", "testsrc=s=64x36:r=25:d=16", "-vf", f"settb=1/1000,setpts='(N+{shift})/25/TB'"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-fps_mode", "passthrough", uneven], check=True)
    assert open_clip(uneven).stop == 400
    with pytest.raises(ValueError, match="frame rate"):
        open_clip(uneven, 4)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_sound_that_ends_a_little_later(video, tmp_path):
    longer = tmp_path / "longer.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-f", "lavfi", "-i", "sine=d=3.8", "-c:v", "copy", longer], check=True)
    clip = open_clip(longer)
    assert clip.stop == len(list(clip.frames())) == 75
    with pytest.raises(ValueError, match="3.0 s long"):
        open_clip(longer, 3.2)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("lengths", [(6, 6), (8, 4), (4, 8)])
def test_recordings_joined_into_one_file(tmp_path, lengths):
    """Each part of a .ts can start its clock at zero. Only as much as the longest part was read, and nothing said so."""
    film = tmp_path / "film.ts"
    with open(film, "wb") as joined:
        for n, length in enumerate(lengths):
            part = tmp_path / f"{n}.ts"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s=160x96:r=25:d={length}", "-pix_fmt", "yuv420p", part], check=True)
            joined.write(part.read_bytes())
    # also for a part before the second one: a jump by time can land in either
    for start, duration in ((0, None), (1, None), (0, 11), (9, 1), (1, 2)):
        with pytest.raises(ValueError, match=f"joined .* {lengths[0]}.0 s.*ffmpeg -i"):
            open_clip(film, start, duration)
    subprocess.run(["ffmpeg", "-v", "error", "-i", film, "-vf", "fps=25", tmp_path / "repaired.mp4"], check=True)
    assert abs(open_clip(tmp_path / "repaired.mp4").stop - 300) <= 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("gap", [0.6, 0.9])
def test_a_short_dropout_is_not_a_seam(tmp_path, gap):
    """The picture after a dropout is stored before a few from before it, so the clock seems to fall back."""
    film = tmp_path / "film.mp4"
    holed = ["-vf", f"select='not(between(t,30.2,{30.2 + gap}))'", "-fps_mode", "vfr", "-pix_fmt", "yuv420p"]
    holed += ["-x264-params", "b-adapt=0:bframes=3:scenecut=0"]
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=60", *holed, film], check=True)
    clip = open_clip(film)
    assert clip.stop == len(list(clip.frames())) > 1750


@pytest.mark.parametrize("page", ["match.mp4", "watch.html"])
def test_two_links_with_the_same_file_name(tmp_path, page):
    """Direct links are often all called match.mp4, and the pages of a site can share a title. The second gave the video of the first."""
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    for name in ("one", "two"):
        (tmp_path / "site" / name).mkdir(parents=True)
        (tmp_path / "site" / name / "match.mp4").write_bytes(name.encode() * 1000)
        (tmp_path / "site" / name / "watch.html").write_text("<title>Club TV</title><video src='match.mp4'></video>")
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=tmp_path / "site")) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        links = [f"http://127.0.0.1:{server.server_port}/{name}/{page}" for name in ("one", "two")]
        got = [download(link, tmp_path / "out") for link in links]
        server.shutdown()
    assert [path.read_bytes()[:3] for path in got] == [b"one", b"two"]


@pytest.mark.parametrize("picture, sound, chosen", [
    (("mp4", "avc1.64"), ("m4a", "mp4a.40"), "1+2"),
    (("webm", "vp9"), ("m4a", "mp4a.40"), "1+2"),
    (("mp4", "avc1.64"), ("webm", "opus"), "1+2"),
    (("mp4", "avc1.64"), None, "1"),
    (("webm", "vp8"), ("webm", "opus"), "1"),  # cannot be joined in an mp4
])
def test_the_sound_is_fetched_too(tmp_path, monkeypatch, picture, sound, chosen):
    import yt_dlp

    asked = []
    monkeypatch.setattr("soccer_vision.video.shutil.which", lambda _: "ffmpeg")

    class Fake(yt_dlp.YoutubeDL):
        def extract_info(self, url, download=True, **more):
            asked.append(self.params)
            return {"id": "x", "title": "goal", "ext": "mp4"}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", Fake)
    download("https://example.org/x", tmp_path)
    monkeypatch.undo()
    formats = [{"format_id": "1", "url": "https://example.org/1", "ext": picture[0], "vcodec": picture[1], "acodec": "none", "height": 1080}]
    if sound:
        formats.append({"format_id": "2", "url": "https://example.org/2", "ext": sound[0], "vcodec": "none", "acodec": sound[1]})
    options = {"format": asked[0]["format"], "quiet": True, "simulate": True, "allow_unplayable_formats": True}
    info = yt_dlp.YoutubeDL(options).process_ie_result({"id": "x", "title": "goal", "extractor": "x", "formats": formats}, download=False)
    assert info["format_id"] == chosen
    assert asked[0]["merge_output_format"] == "mp4"


@pytest.mark.parametrize("where", ["detector", "motion", "progress", "pitch model", "camera fit", "number reader"])
def test_python_ends_cleanly_after_an_error(tmp_path, where):
    """It crashed at the end when a thread was still reading the video, after the message was shown."""
    long = tmp_path / "long.mp4"
    writer = cv2.VideoWriter(str(long), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    for n in range(1500):
        writer.write(np.full((360, 640, 3), n % 200, np.uint8))
    writer.release()
    script = f"""
import sys
import numpy as np
from types import SimpleNamespace as Fake
from soccer_vision import cli, detect, numbers, pitch, video
from soccer_vision.track import People

where = {where!r}
def fails(*_, **__):
    raise RuntimeError("out of memory")
def work(args):
    clip = video.open_clip({str(long)!r})
    if where in ("detector", "motion", "progress"):
        if where == "progress":
            video.time = Fake(monotonic=iter([0, 0, 99]).__next__)
            video.print = fails
        motion = fails if where == "motion" else lambda image: np.eye(3)
        list(video.ahead(detect.detect(clip, fails if where == "detector" else lambda images, moves: images, motion)))
    elif where == "number reader":
        rows = 1500
        people = People(np.arange(rows), np.ones(rows, int), np.tile([10.0, 10, 60, 150], (rows, 1)), np.ones(rows), np.zeros(rows, int), np.zeros((rows, 3)))
        numbers.read_numbers(clip, people, fails)
    else:
        found = lambda images: [(1, 2)] * len(images)
        pitch.find_pitch(clip, Fake(markings=fails if where == "pitch model" else found, fit=fails))
cli._show = work
sys.exit(cli.main(["show", "x"]))
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stderr.strip()) == (1, "soccer-vision: out of memory")


def test_python_ends_when_a_thread_was_slow_to_start():
    """The inner one of two could be stopped first, and the outer one then waited for it for ever."""
    script = """
import itertools, threading, time
from soccer_vision.video import ahead

start = threading.Thread.start
def slow_start(self):
    start(self)
    if threading.current_thread() is threading.main_thread():
        time.sleep(0.3)
threading.Thread.start = slow_start
def pictures():
    for n in itertools.count():
        time.sleep(0.01)
        yield n
kept = ahead(n for n in ahead(pictures()))
for n in itertools.islice(kept, 60):  # until there is nothing waiting any more
    pass
print(n)
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert (done.returncode, done.stdout, done.stderr) == (0, "59\n", "")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("slow, start", [(100, 4), (400, 20)])
def test_a_start_after_a_slower_part_without_ffprobe(tmp_path, monkeypatch, slow, start):
    """The pictures came from seconds later than was asked for. A start after 10 seconds is jumped to."""
    uneven = tmp_path / "uneven.mp4"
    source = ["-f", "lavfi", "-i", f"testsrc=s=64x36:r=25:d={slow / 25 + 8}"]
    slower = f"setpts='if(lt(N,{slow}),2*N,N+{slow})/25/TB'"
    subprocess.run(["ffmpeg", "-v", "error", *source, "-vf", slower, "-fps_mode", "vfr", "-enc_time_base", "1/25", uneven], check=True)
    monkeypatch.setattr("soccer_vision.video.shutil.which", lambda _: None)
    with pytest.raises(ValueError, match="frame rate"):
        list(open_clip(uneven, start, 1).frames())


def test_a_lower_picture_with_sound_is_better_than_none(tmp_path, monkeypatch):
    import yt_dlp

    asked = []
    monkeypatch.setattr("soccer_vision.video.shutil.which", lambda _: "ffmpeg")

    class Fake(yt_dlp.YoutubeDL):
        def extract_info(self, url, download=True, **more):
            asked.append(self.params)
            return {"id": "x", "title": "goal", "ext": "mp4"}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", Fake)
    download("https://example.org/x", tmp_path)
    monkeypatch.undo()
    options = {"format": asked[0]["format"], "format_sort": asked[0]["format_sort"], "quiet": True, "simulate": True}
    for height, chosen in (720, "2"), (360, "1"):  # players in 360 lines are too small
        formats = [
            {"format_id": "2", "url": "https://example.org/2", "ext": "mp4", "vcodec": "avc1.64", "acodec": "mp4a.40", "height": height},
            {"format_id": "1", "url": "https://example.org/1", "ext": "mp4", "vcodec": "avc1.64", "acodec": "none", "height": 1080},
        ]
        one = {"id": "x", "title": "goal", "extractor": "x", "formats": formats}
        assert yt_dlp.YoutubeDL(options).process_ie_result(one, download=False)["format_id"] == chosen
