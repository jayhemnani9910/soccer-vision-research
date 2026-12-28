"""Cut the moments of a match out of the video, one file per event."""

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2

from .draw import encoder

RUN_UP_S = 12  # in some files, as from a TV recorder, ffmpeg can only start at the next full picture after a time


def cut_clips(video: Path, size: tuple[int, int], events: list, folder: Path, before: float, after: float) -> Iterator[Path]:
    """`events` are rows of the events table. The clips have the sound of the video, if it has any."""
    if not video.is_file():
        raise ValueError(f"The video is no longer at {video}: say where it is with --video")
    codec = encoder(*size)
    if not codec:
        raise ValueError("Cutting clips needs ffmpeg: install it first")
    # ffmpeg counts from where the file starts, the events from the first picture, and sound can start earlier
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time:format=start_time", "-of", "json"]
    starts = json.loads(subprocess.run([*command, str(video)], capture_output=True, check=True).stdout)
    late = float(starts["streams"][0].get("start_time", 0)) - float(starts["format"].get("start_time", 0))
    folder.mkdir(parents=True, exist_ok=True)
    for e in events:
        minutes, seconds = divmod(e["time"], 60)
        who = f"{e['team'] or ''}{e['player'] or ''}"
        name = "-".join(filter(None, [f"{int(minutes):03d}m{seconds:05.2f}s", e["event"].replace(" ", "-"), who]))
        path = folder / f"{name}.mp4"
        start = max(0, e["time"] - before)
        part = path.with_name("part." + path.name)
        jump = max(0, start + late - RUN_UP_S)
        command = ["ffmpeg", "-v", "error", "-y", "-ss", f"{jump:.3f}", "-i", str(video)]
        command += ["-ss", f"{start + late - jump:.3f}", "-t", f"{e['time'] + after - start:.3f}"]
        command += ["-map", "0:v:0", "-map", "0:a:0?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *codec, "-pix_fmt", "yuv420p"]
        command += ["-c:a", "aac", "-movflags", "+faststart", str(part)]
        # without a full picture to start from, ffmpeg writes a clip of nothing but sound and is content
        if subprocess.run(command, stdin=subprocess.DEVNULL).returncode or not cv2.VideoCapture(str(part)).grab():
            part.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg could not write {path}")
        yield part.replace(path)
