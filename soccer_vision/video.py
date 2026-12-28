"""Reading video files, and fetching a link with yt-dlp."""

import atexit
import contextlib
import hashlib
import json
import math
import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

END_SLACK_S = 1.0
JUMP_S = 10  # a start before this is read up to, not jumped to
CLOCK_SLACK_S = 0.5
TRIES = 4  # for a download
WAIT_S = 5
FETCHED = "fetched.json"  # which file came from which link
REPAIR = "Repair it first: ffmpeg -i VIDEO -vf fps=25 repaired.mp4"


@dataclass(frozen=True)
class Clip:
    """The part of a video to work on. Frame numbers are always those of the whole file."""

    path: str
    width: int
    height: int
    fps: float
    start: int
    stop: int
    step: int  # 50 and 60 fps video is read at every second frame

    @property
    def rate(self) -> float:
        """Frames per second after skipping."""
        return self.fps / self.step

    @property
    def numbers(self) -> range:
        return range(self.start, self.stop, self.step)

    def frames(self, every: int = 1, first: int = 0) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (frame number, BGR image) for every `every`-th frame that is used, from frame `first` on.

        Everything before `first` is read as well: in a file with lost frames a jump lands on another picture."""
        cap = cv2.VideoCapture(self.path)
        try:
            # near the beginning a jump in a recording from TV can land seconds away and not say so
            begin, clock = self.start if self.start > JUMP_S * self.fps else 0, None
            if begin:
                if cap.grab():  # the first picture says how the times in this file begin
                    clock = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                cap.set(cv2.CAP_PROP_POS_FRAMES, self.start)
                if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != self.start:
                    # some files cannot jump there: read on from the beginning
                    cap.release()
                    cap, begin, clock = cv2.VideoCapture(self.path), 0, None
            for n in range(begin, self.stop):
                if not cap.grab():
                    # the length in the file is often a few frames too long, but not this much
                    if (self.stop - n) / self.fps > END_SLACK_S:
                        raise ValueError(f"{self.path} cannot be read past {n / self.fps:.1f} s. {REPAIR}")
                    return
                now_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                ahead_s = now_s - n / self.fps
                # 0 is said of a frame without a time, as some AVI files have
                if clock is None and (now_s or n == 0):
                    clock = ahead_s
                if n >= max(first, self.start) and (n - self.start) % (self.step * every) == 0:
                    if now_s and abs(ahead_s - clock) > CLOCK_SLACK_S:
                        raise ValueError(f"The frame rate of {self.path} changes along the way. {REPAIR}")
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Frame {n} of {self.path} cannot be read. {REPAIR}")
                    yield n, frame
        finally:
            cap.release()


def samples(clip: Clip, count: int) -> Iterator[np.ndarray]:
    """A few pictures spread over the clip, found by jumping, which is quick in a long video."""
    cap = cv2.VideoCapture(clip.path)
    try:
        for n in np.linspace(clip.start, clip.stop - 1, min(count, clip.stop - clip.start) + 2).astype(int)[1:-1]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
            ok, image = cap.read()
            if ok:
                yield image
    finally:
        cap.release()


def open_clip(path: str | Path, start_s: float = 0, duration_s: float | None = None, rate: float = 25) -> Clip:
    """`rate` is about how many frames a second to use. Slower video is used whole."""
    if not (math.isfinite(start_s) and start_s >= 0):
        raise ValueError("The start must be 0 or more seconds")
    if duration_s is not None and not (math.isfinite(duration_s) and duration_s > 0):
        raise ValueError("The duration must be more than 0 seconds")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {path} as a video")
        ok, first = cap.read()
        if not ok:
            raise ValueError(f"{path} has no readable frames")
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not 1 <= fps <= 240:
        raise ValueError(f"{path} reports {fps} frames per second, which cannot be right")
    if total <= 0:
        raise ValueError(f"{path} does not say how long it is; re-encode it with ffmpeg first")
    shown, hidden = _times(path)
    total = min(total, len(shown)) if hidden else total
    missing_s = (total - len(shown)) / fps
    if shown and "N/A" not in shown and 0 < missing_s <= END_SLACK_S + max(0, first_picture_s(path)):
        total = len(shown)  # the length in the file is that of the sound, which starts earlier or ends later
    start = round(start_s * fps)
    joined_s = _joined_s(shown, fps)
    if joined_s is not None:  # whatever part is asked for: a jump by time can land in either recording
        raise ValueError(f"{path} is joined from several recordings, and its clock starts again after {joined_s:.1f} s. {REPAIR}")
    stop = total if duration_s is None else min(total, start + round(duration_s * fps))
    if start >= stop:
        raise ValueError(f"Nothing to read: the video is {total / fps:.1f} s long")
    _check_times(path, shown, fps, total, start, stop)
    height, width = first.shape[:2]
    return Clip(str(path), width, height, fps, start, stop, max(1, round(fps / rate)))


def _times(path: str | Path) -> tuple[list[str], int]:
    """The times of the frames that are shown, and how many are in the file but never shown: when a video was
    trimmed without encoding it again, it still holds some of what comes before."""
    if not shutil.which("ffprobe"):
        return [], 0
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0"]
    lines = subprocess.run([*command, str(Path(path).resolve())], capture_output=True, text=True).stdout.split()
    frames = [line.split(",")[:2] for line in lines if "," in line]
    shown = [time for time, flags in frames if "D" not in flags]
    return shown, len(frames) - len(shown)


def _joined_s(times: list[str], fps: float) -> float | None:
    """When the clock of a file falls back for good, as at the seam of two recordings: the length in the file is then
    only that of the longest one."""
    times = np.array([time for time in times if time != "N/A"], float)
    latest = np.maximum.accumulate(times)
    behind = latest - times > CLOCK_SLACK_S
    # frames are stored a little out of order: up to 16 of them can come after a later one
    for seam in np.flatnonzero(behind[1:] & ~behind[:-1]) + 1:
        if len(behind) > seam + 16 and behind[seam : seam + 17].all():
            return latest[seam] - times[:seam].min() + 1 / fps
    return None


def _check_times(path: str | Path, times: list[str], fps: float, total: int, start: int, stop: int) -> None:
    """Refuse a video that `frames` would refuse too, but maybe only an hour into a match."""
    # some files have no times, or a packet for each half of a frame: then it is left to `frames`
    if not times or "N/A" in times or len(times) > total + max(5, 0.01 * total):
        return
    if (stop - len(times)) / fps > END_SLACK_S:
        raise ValueError(f"{path} cannot be read past {len(times) / fps:.1f} s. {REPAIR}")
    times = np.sort(np.array(times, float))
    # from the first picture on: a change before the start would make us start at another moment
    ahead_s = (times - times[0] - np.arange(len(times)) / fps)[start:stop]
    if len(ahead_s) and max(np.abs(ahead_s).max(), np.abs(ahead_s - ahead_s[0]).max()) > CLOCK_SLACK_S:
        raise ValueError(f"The frame rate of {path} changes along the way. {REPAIR}")


# how far ffmpeg looks for a stream: in a recording from TV the sound can start later than the few seconds it looks by itself
LOOK_FAR = ["-analyzeduration", "60M", "-probesize", "200M"]


def first_picture_s(path: str | Path, of: str = "v:0") -> float:
    """ffmpeg counts from where the file starts, we count from the first picture, and sound can start earlier.
    With `of` a:0 it is when the sound starts."""
    command = ["ffprobe", "-v", "error", *LOOK_FAR, "-select_streams", of]
    command += ["-show_entries", "stream=start_time:format=start_time", "-of", "json"]
    starts = json.loads(subprocess.run([*command, str(Path(path).resolve())], capture_output=True, check=True).stdout)
    return float((starts["streams"] or [{}])[0].get("start_time", 0)) - float(starts["format"].get("start_time", 0))


_running = []  # the threads of `ahead`, the outer one first when one reads from another


@atexit.register
def _stop_reading() -> None:
    """After an error the traceback can hold on to some of them, and Python crashes when it ends while one reads a video."""
    while _running:
        stop, thread = _running.pop(0)
        stop.set()
        thread.join()


def ahead(items: Iterator, size: int = 8) -> Iterator:
    """The same items, but fetched in a second thread, so the next one is ready when it is asked for."""
    ready, stop, end = queue.Queue(size), threading.Event(), object()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def work():
        try:
            for item in items:
                if not put((item, None)):
                    return
            put((end, None))
        except BaseException as e:  # raised again below, in the thread that waits for the item
            put((end, e))

    thread = threading.Thread(target=work, daemon=True)
    _running.append((stop, thread))  # before it starts one itself: stopped first, that one would leave it waiting
    thread.start()
    try:
        while True:
            item, error = ready.get()
            if error:
                raise error
            if item is end:
                return
            yield item
    finally:
        stop.set()
        thread.join()
        with contextlib.suppress(ValueError):  # Python is ending
            _running.remove((stop, thread))


def with_progress(frames: Iterator, clip: Clip, every_s: float = 15) -> Iterator:
    """Pass frames on, and say now and then how far along they are. Items start with the frame number."""
    first = None  # not the start of the clip when an earlier run did a part of it
    for item in frames:
        if first is None:
            first, began = item[0], time.monotonic()  # that earlier part may have to be read again first
            last = began
        yield item
        now = time.monotonic()
        if now - last >= every_s:
            last = now
            at = item[0] + clip.step
            left = (now - began) * max(clip.stop - at, 0) / (at - first)
            print(f"  {(at - clip.start) / (clip.stop - clip.start):.0%}, about {left / 60:.0f} min left", flush=True)


def check_source(source: str) -> None:
    if not is_link(source) and not Path(source).is_file():
        raise ValueError(f"No such file: {source}")


def is_link(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def download(url: str, folder: Path) -> Path:
    """The video of a link in `folder`, fetched only once: a run that goes on must not need the site again."""
    note = folder / FETCHED
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        path = folder / json.loads(note.read_text(encoding="utf-8"))[url]
        if path.is_file():
            print(f"{path.name}: already fetched")
            return path
    path = _fetch(url, folder)
    note.write_text(json.dumps({url: path.name}), encoding="utf-8")
    return path


def _fetch(url: str, folder: Path) -> Path:
    """Fetch a video link into `folder`, at most 1080p. The models gain nothing from 4K."""
    import yt_dlp

    # separate video streams go above 720p; ffmpeg joins them with the sound, for the annotated video and `clips`. Only as mp4:
    # other files do not say how long the picture is when the sound is longer
    video, sort = "bestvideo[height<=1080][vcodec^=avc1]", []
    if shutil.which("ffmpeg"):
        sound = "(bestaudio[ext=mp4]/bestaudio[ext=m4a]/bestaudio[acodec~='^(opus|vorbis)'])"
        joined = "best[height<=1080][height>=720]"  # with sound, and players still large enough
        video = f"{video}+{sound}/bestvideo[height<=1080][vcodec~='^(vp0?9|av01|hev1|hvc1)']+{sound}/{joined}/{video}"
        # YouTube often cuts off a plain file at 40 MB, but not the same video in segments, which ffmpeg puts right
        sort = ["res", "fps", "+proto"]
    began = []
    options = {
        "progress_hooks": [lambda _: began.append(True)],
        "outtmpl": str(folder / "%(title).80B.%(id)s.%(ext)s"),
        "format": f"{video}/bestvideo[height<=1080]/best[height<=1080]/best",
        "format_sort": sort,
        "merge_output_format": "mp4",
        "js_runtimes": {name: {} for name in ("deno", "node", "bun", "quickjs")},  # any that is installed
        "noplaylist": True,
        "restrictfilenames": True,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        try:
            # look before fetching: a list would be fetched whole, and a live stream never ends
            info = ydl.extract_info(url, download=False, process=False)
            while info and info.get("_type") in ("url", "url_transparent"):
                info = ydl.extract_info(info["url"], download=False, process=False)
            if not info or info.get("_type", "video") != "video":
                raise ValueError(f"{url} is not one video: give the link of a single video")
            if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
                raise ValueError(f"{url} is a live stream: wait until it has ended")
            if info.get("extractor_key") in ("Generic", "HTML5MediaEmbed"):
                # only named after the file or the page: match.mp4 of another link would be taken for this one, or go on where that one stopped
                ydl.params["outtmpl"]["default"] = str(folder / f"%(title).80B.{hashlib.sha256(url.encode()).hexdigest()[:8]}.%(ext)s")
            for left in reversed(range(TRIES)):
                try:
                    info = ydl.extract_info(url, download=True)
                    break
                except yt_dlp.utils.DownloadError:
                    # asked again, it goes on with what is already there; one that never began will not
                    if not left or not began:
                        raise
                    print(f"The download broke off, trying again in {WAIT_S} seconds", flush=True)
                    time.sleep(WAIT_S)
        except yt_dlp.utils.DownloadError as e:
            raise ValueError(f"Cannot download {url}: {e}\nIf you can get the video another way, give the file instead") from None
        return Path(ydl.prepare_filename(info))
