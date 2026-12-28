"""Run every step on one video."""

import hashlib
import pickle
import time
from pathlib import Path

import torch

from . import finder
from .detect import BATCH, Detector, detect, find_ball_colour
from .match import Match, assemble, crowded_share
from .motion import Motion
from .numbers import NumberReader, read_numbers
from .pick import weigh
from .pitch import PitchFinder, find_pitch
from .spot import HOP, QUICK_HOP, Spotter
from .store import ANNOTATED, EXPORTED, FILE, is_result, save
from .track import Tracker
from .video import Clip, ahead, check_source, download, is_link, open_clip
from .weights import WEIGHTS, DownloadError, fetch


PARTLY = "people and ball, partly"
SAVE_EVERY_S = 300
LONG = 5_000  # frames from which it pays to compile the networks for people and ball
LONG_REST = 40_000  # the same for pitch and events: slower to compile, and used less
WIDE = 2.5  # wider than any film or TV picture: a stitched panorama
CROWDED = 0.1  # share of frames with too many people in a team that is worth a warning
QUICK_RATE = 12.5  # frames a second in quick mode

# the source files whose change makes a saved step out of date
CODE = {
    "people and ball": ("video.py", "detect.py", "yolo.py", "motion.py", "finder.py", "pick.py", "track.py", "vendor/wasb"),
    "shirt numbers": ("video.py", "numbers.py", "vendor/parseq"),
    "pitch": ("video.py", "ground.py", "pitch.py", "yolo.py", "vendor/pnlcalib"),
    "events": ("video.py", "spot.py", "yolo.py", "vendor/tdeed"),
}


CODE[PARTLY] = CODE["which one is the ball"] = CODE["people and ball"]
CODE["shirt numbers"] += CODE["people and ball"]


def _code_hash(step: str) -> str:
    here = Path(__file__).parent
    files = [f for name in CODE.get(step, ()) for f in sorted((here / name).rglob("*.py")) or [here / name]]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def pick_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _follow(clip: Clip, detector, steps: "Steps"):
    """People, cuts and ball candidates. A long video is saved now and then."""
    find_ball_colour(clip, detector)
    tracker, balls, motion, last = Tracker(clip.rate), {}, Motion(), None
    first, saved = clip.start, steps.load(PARTLY)
    if saved:
        first, balls, tracker, motion = saved
        print(f"  going on from {(first - clip.start) / (clip.stop - clip.start):.0%}, once the video is read up to there")
    for n, image, found in ahead(detect(clip, detector, motion, first)):
        # the models look at a few frames at a time, and a run that goes on must make the same groups
        if (n - first) / clip.fps >= SAVE_EVERY_S and (n - clip.start) // clip.step % BATCH == 0:
            first = n
            motion = Motion()  # the other one is already further ahead
            motion(last)
            steps.save(PARTLY, (n, balls, tracker, motion))
        tracker.starts_shot(n, image)
        last = image
        tracker.update(n, image, found)
        balls[n] = found.seen
    return tracker.people(), tracker.cuts, balls


class Steps:
    """Keeps the result of each slow step on disk, so a run that was stopped can go on where it was."""

    def __init__(self, folder: Path, clip: Clip, without: tuple[str, ...] = (), quick: bool = False):
        self.folder = folder
        stat = Path(clip.path).stat()
        # a saved step only counts for the same video, the same part of it, the same models and the same mode
        self.key = (clip, quick, stat.st_size, stat.st_mtime_ns, tuple(w.sha256 for n, w in WEIGHTS.items() if n not in without))
        folder.mkdir(parents=True, exist_ok=True)

    def load(self, name: str):
        """What was saved for this very work, or None."""
        try:
            with open(self.folder / f"{name}.pkl", "rb") as f:
                key, result = pickle.load(f)
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError, ValueError):
            return None
        return result if key == (self.key, _code_hash(name)) else None

    def save(self, name: str, result) -> None:
        part = self.folder / f"{name}.part"
        with open(part, "wb") as f:
            pickle.dump(((self.key, _code_hash(name)), result), f)
        part.replace(self.folder / f"{name}.pkl")

    def run(self, name: str, work):
        saved = self.load(name)
        if saved is not None:
            print(f"{name}: already done")
            return saved
        print(f"{name} ...", flush=True)
        began = time.monotonic()
        result = work()
        if name == "people and ball":  # found afresh, they are not always the very same
            for made_from_it in ("which one is the ball", "shirt numbers"):
                (self.folder / f"{made_from_it}.pkl").unlink(missing_ok=True)
        self.save(name, result)
        print(f"{name}: {time.monotonic() - began:.0f} s", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # the next step loads another model
        return result


def analyze(
    source: str, out: Path, start_s: float = 0, duration_s: float | None = None, device: str | None = None, quick: bool = False
) -> tuple[Match, Path]:
    """Analyse a video file or link. Returns the match and the path of the saved database.

    `quick` looks at every second picture, leaves out the slowest ball model and looks for events half as often."""
    device = device or pick_device()
    check_source(source)
    # full paths: ffmpeg takes a name like "derby-2:1.mp4" for a web address
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = [out / ANNOTATED, *(out / "csv" / f"{table}.csv" for table in EXPORTED)]
    if (out / FILE).exists():
        if not is_result(out / FILE):
            raise ValueError(f"{out / FILE} is there, but it is not a result of this tool: use another output folder")
    else:
        for file in files:  # they would be overwritten, or taken for those of this video
            if file.exists() and file != Path(source).resolve():
                raise ValueError(f"{file} is there, but no result that it could belong to: use another output folder")
    video = (download(source, out) if is_link(source) else Path(source)).resolve()
    if video.parent == out and video.name in (ANNOTATED, f"part.{ANNOTATED}"):
        raise ValueError(f"{video} would be overwritten: use another output folder")
    clip = open_clip(video, start_s, duration_s, QUICK_RATE if quick else 25)
    notes, without = [], []
    if quick:
        without.append("ball-heatmap")
        notes.append("Quick mode: people and ball are found less often")
    if clip.width > WIDE * clip.height:
        notes.append("Very wide picture: people are small in it, and ball, pitch and events cannot be trusted. Cut out the part with the play first")
        print(notes[-1])
    for name in finder.MODELS:
        if name in without:
            continue
        try:
            fetch(name)
        except DownloadError as e:
            without.append(name)
            notes.append(f"The ball is found less often: {e}")
            print(notes[-1])
    unused = list(without)
    steps = Steps(out / "steps", clip, tuple(without), quick)
    frames = len(clip.numbers) if device != "cpu" else 0
    people, cuts, balls = steps.run("people and ball", lambda: _follow(clip, Detector(device, tuple(without), frames >= LONG), steps))
    (steps.folder / f"{PARTLY}.pkl").unlink(missing_ok=True)
    moves = {n: seen.motion for n, seen in balls.items()}
    balls = steps.run("which one is the ball", lambda: weigh(balls, cuts, clip.width, clip.rate))
    fits = steps.run("pitch", lambda: find_pitch(clip, PitchFinder(device, frames >= LONG_REST)))
    try:
        read = steps.run("shirt numbers", lambda: read_numbers(clip, people, NumberReader(device)))
    except DownloadError as e:
        read = None
        unused.append("shirt-numbers")
        notes.append(f"No shirt numbers: {e}")
        print(notes[-1])
    try:
        hits = steps.run("events", lambda: Spotter(device, QUICK_HOP if quick else HOP, frames >= LONG_REST)(clip))
    except DownloadError as e:
        # its files come from places that can refuse a download; the rest is still worth having
        hits = []
        unused += ["ball-actions", "gate-shift"]
        notes.append(f"No events: {e}")
        print(notes[-1])
    match = assemble(clip, people, cuts, balls, fits, hits, moves, read)
    if match.colours is None:
        notes.append("No teams: too few players were seen, or their shirts look alike")
    crowded = crowded_share(match)
    if crowded > CROWDED:
        notes.append(f"Teams are unsure: one of them has more than 11 people in {crowded:.0%} of frames. Low sun, or people beside the pitch, can cause this")
    if not fits:
        notes.append("No positions in metres: the pitch markings could not be matched")
    path = save(match, source, out, notes, unused)
    for file in files:  # these belong to the result that was just replaced
        file.unlink(missing_ok=True)
    return match, path
