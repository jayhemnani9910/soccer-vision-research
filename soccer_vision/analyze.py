"""Run every step on one video."""

import pickle
import time
from pathlib import Path

import torch

from .detect import Detector, detect
from .match import Match, assemble
from .pitch import PitchFinder, find_pitch
from .spot import Spotter
from .store import save
from .track import Tracker
from .video import Clip, ahead, download, is_link, open_clip
from .weights import WEIGHTS


def pick_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _follow(clip: Clip, device: str):
    detector, tracker, balls = Detector(device), Tracker(clip.rate), {}
    for n, image, found in ahead(detect(clip, detector)):
        tracker.update(n, image, found)
        balls[n] = found.ball
    return tracker.people(), tracker.cuts, balls


class Steps:
    """Keeps the result of each slow step on disk, so a run that was stopped can go on where it was."""

    def __init__(self, folder: Path, clip: Clip):
        self.folder = folder
        stat = Path(clip.path).stat()
        # a saved step only counts for the same video, the same part of it and the same models
        self.key = (clip, stat.st_size, stat.st_mtime_ns, tuple(w.sha256 for w in WEIGHTS.values()))
        folder.mkdir(parents=True, exist_ok=True)

    def run(self, name: str, work):
        path = self.folder / f"{name}.pkl"
        if path.exists():
            try:
                key, result = pickle.loads(path.read_bytes())
            except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, ValueError):
                key = None
            if key == self.key:
                print(f"{name}: already done")
                return result
        print(f"{name} ...", flush=True)
        began = time.monotonic()
        result = work()
        part = path.with_suffix(".part")
        part.write_bytes(pickle.dumps((self.key, result)))
        part.replace(path)
        print(f"{name}: {time.monotonic() - began:.0f} s", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # the next step loads another model
        return result


def analyze(
    source: str, out: Path, start_s: float = 0, duration_s: float | None = None, device: str | None = None
) -> tuple[Match, Path]:
    """Analyse a video file or link. Returns the match and the path of the saved database."""
    device = device or pick_device()
    out.mkdir(parents=True, exist_ok=True)
    video = download(source, out) if is_link(source) else Path(source)
    if not video.is_file():
        raise ValueError(f"No such file: {video}")
    clip = open_clip(video, start_s, duration_s)
    steps = Steps(out / "steps", clip)
    people, cuts, balls = steps.run("people and ball", lambda: _follow(clip, device))
    fits = steps.run("pitch", lambda: find_pitch(clip, PitchFinder(device)))
    notes = []
    try:
        hits = steps.run("events", lambda: Spotter(device)(clip))
    except RuntimeError as e:
        if isinstance(e, torch.OutOfMemoryError):
            raise
        # its files come from places that can refuse a download; the rest is still worth having
        hits = []
        notes.append(f"No events: {e}")
        print(notes[-1])
    match = assemble(clip, people, cuts, balls, fits, hits)
    if match.colours is None:
        notes.append("No teams: too few players were seen")
    if not fits:
        notes.append("No positions in metres: the pitch markings could not be matched")
    return match, save(match, source, out, notes)
