"""Cut the moments of a match out of the video, one file per event."""

import json
import math
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2

from .draw import encoder, sound_works
from .video import first_picture_s

# in some files, as from a TV recorder, ffmpeg can only start at the next full picture after a time: start this much earlier
RUN_UP_S = 12, 120, math.inf  # the next one when the picture came too late
LATE_S = 0.1


def cut_clips(
    video: Path, size: tuple[int, int], events: list, folder: Path, before: float, after: float, skipped: float = 0, mark: str = ""
) -> Iterator[Path]:
    """`events` are rows of the events table. The clips have the sound of the video, if it has any.

    `skipped` is how many seconds of the analysed video are missing at the start of `video`, `mark` ends the file names."""
    if not video.is_file():
        raise ValueError(f"The video is no longer at {video}: say where it is with --video")
    codec = encoder(*size)
    if not codec:
        raise ValueError("Cutting clips needs ffmpeg: install it first")
    late = first_picture_s(video) - skipped
    sound = ["-map", "0:a:0", "-c:a", "aac"] if sound_works(["-i", str(video)]) else []
    folder.mkdir(parents=True, exist_ok=True)
    for e in events:
        minutes, seconds = divmod(e["time"], 60)
        who = f"{e['team'] or ''}{e['player'] or ''}"
        name = "-".join(filter(None, [f"{int(minutes):03d}m{seconds:05.2f}s", e["event"].replace(" ", "-"), who, mark]))
        path = folder / f"{name}.mp4"
        start = max(skipped, e["time"] - before)
        part = path.with_name("part." + path.name)
        for run_up in RUN_UP_S:
            jump = max(0, start + late - run_up)
            command = ["ffmpeg", "-v", "error", "-y", "-ss", f"{jump:.3f}", "-i", str(video)]
            command += ["-ss", f"{start + late - jump:.3f}", "-t", f"{e['time'] + after - start:.3f}"]
            command += ["-map", "0:v:0", *sound, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *codec, "-pix_fmt", "yuv420p"]
            command += ["-movflags", "+faststart", str(part)]
            # without a full picture to start from, ffmpeg writes a clip of nothing but sound and is content
            if subprocess.run(command, stdin=subprocess.DEVNULL).returncode or not cv2.VideoCapture(str(part)).grab():
                part.unlink(missing_ok=True)
                raise RuntimeError(f"ffmpeg could not write {path}")
            if not jump or _picture_starts(part) <= LATE_S:
                break
        yield part.replace(path)


def _picture_starts(clip: Path) -> float:
    """Seconds from the beginning of a clip to its first picture."""
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time", "-of", "json"]
    found = json.loads(subprocess.run([*command, str(clip.resolve())], capture_output=True, check=True).stdout)
    return float(found["streams"][0].get("start_time", 0))
