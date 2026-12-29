"""The video again, with everything that was found drawn on it."""

import bisect
import contextlib
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .match import Match
from .ground import LENGTH, WIDTH
from .store import team_name
from .teams import REFEREE
from .track import rows_by
from .video import LOOK_FAR, Clip, ahead, first_picture_s, with_progress

GREY, WHITE, YELLOW, BLACK = (150, 150, 150), (255, 255, 255), (0, 230, 255), (0, 0, 0)
EVENT_S = 1.5  # how long an event stays on screen
HAS_COLOUR, STRONG = 8, 60  # Lab: a shirt with less is white, grey or black; one with more is drawn at least this strong
TOO_ALIKE = 40  # Lab: two shades of one colour are drawn as a light and a dark one
WARM_LIGHT = 25  # Lab: a white shirt under lamps looks this yellow at most, and yellow rings are for referees
MAP_SCALE = 3  # pixels per metre on the small pitch


ENCODERS = (
    ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "26"],  # on the graphics card, twice as fast
    ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"],
)


def encoder(width: int, height: int) -> list[str] | None:
    """The first encoder that really works here: some need special hardware, and that has a largest size."""
    if not shutil.which("ffmpeg"):
        return None
    trial = ["ffmpeg", "-v", "quiet", "-f", "lavfi", "-i", f"color=s={width + width % 2}x{height + height % 2}:d=0.1", "-pix_fmt", "yuv420p"]
    # without the terminal: ffmpeg reads keys from it, and a run in the background would be stopped for that
    return next((e for e in ENCODERS if not subprocess.run([*trial, *e, "-f", "null", "-"], stdin=subprocess.DEVNULL).returncode), None)


class Writer:
    """Writes H.264 with ffmpeg when it is installed, and plain MPEG-4 otherwise."""

    def __init__(self, path: Path, width: int, height: int, fps: float, sound: list[str]):
        """`sound` is the ffmpeg input that the sound comes from, if there is any."""
        self.path, self.process, self.video = path, None, None
        codec = encoder(width, height)
        if codec:
            command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}"]
            command += ["-r", f"{fps}", "-i", "-", *sound, "-map", "0:v", *(["-map", "1:a:0", "-c:a", "aac"] if sound else [])]
            command += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *codec]
            command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE)
        else:
            self.video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not self.video.isOpened():
                raise RuntimeError(f"Cannot write {path}")

    def write(self, image: np.ndarray) -> None:
        if self.process:
            self.process.stdin.write(memoryview(np.ascontiguousarray(image)).cast("B"))
        else:
            self.video.write(image)

    def close(self) -> None:
        if self.process:
            with contextlib.suppress(BrokenPipeError):  # ffmpeg is gone already, and says why itself
                self.process.stdin.close()
            if self.process.wait():
                raise RuntimeError(f"ffmpeg could not write {self.path}")
        else:
            self.video.release()


def team_colours(match: Match) -> list[tuple[int, int, int]]:
    """BGR drawing colour of team 0 and 1."""
    if match.colours is None:
        return [WHITE, BLACK]
    # shirts on video are dull, and two dull colours look the same on a thin ring
    hue = match.colours[:, 1:] - 128
    strength = np.linalg.norm(hue, axis=1, keepdims=True)
    warm = hue[:, 1:] > np.abs(hue[:, :1])
    coloured = strength > np.where(warm, WARM_LIGHT, HAS_COLOUR)
    hue = np.where(coloured, hue * np.maximum(1, STRONG / np.maximum(strength, 1)), hue)
    light = np.where(coloured, np.maximum(match.colours[:, :1], 140), match.colours[:, :1])
    if np.linalg.norm(np.hstack([light, hue])[0] - np.hstack([light, hue])[1]) < TOO_ALIKE:
        light = np.where(match.colours[:, :1] == match.colours[:, 0].max(), 220, 90)
    lab = np.uint8([np.clip(np.hstack([light, hue + 128]), 0, 255)])
    return [tuple(int(v) for v in c) for c in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0]]


def _text(image, text, at, size, colour):
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, BLACK, max(3, round(size * 6)), cv2.LINE_AA)
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, max(1, round(size * 2)), cv2.LINE_AA)


def _empty_map() -> np.ndarray:
    def px(x, y):
        return round((x + LENGTH / 2 + 3) * MAP_SCALE), round((y + WIDTH / 2 + 3) * MAP_SCALE)

    image = np.full((round((WIDTH + 6) * MAP_SCALE), round((LENGTH + 6) * MAP_SCALE), 3), (60, 110, 50), np.uint8)
    cv2.rectangle(image, px(-LENGTH / 2, -WIDTH / 2), px(LENGTH / 2, WIDTH / 2), WHITE, 1)
    cv2.line(image, px(0, -WIDTH / 2), px(0, WIDTH / 2), WHITE, 1)
    cv2.circle(image, px(0, 0), round(9.15 * MAP_SCALE), WHITE, 1)
    for side in (-1, 1):
        cv2.rectangle(image, px(side * LENGTH / 2, -20.16), px(side * (LENGTH / 2 - 16.5), 20.16), WHITE, 1)
        cv2.rectangle(image, px(side * LENGTH / 2, -9.16), px(side * (LENGTH / 2 - 5.5), 9.16), WHITE, 1)
    return image


def draw(match: Match, path: Path) -> None:
    part = path.with_name("part." + path.name)
    writer = Writer(part, match.clip.width, match.clip.height, match.clip.rate, _sound(match.clip))
    try:
        # reading, drawing and writing overlap
        for image in ahead(_drawn(match)):
            writer.write(image)
        writer.close()
    except KeyboardInterrupt:
        # it reaches ffmpeg too, whose complaint would hide it
        with contextlib.suppress(OSError, RuntimeError):
            writer.close()
        part.unlink(missing_ok=True)
        raise
    except BaseException:
        try:
            writer.close()
        finally:
            part.unlink(missing_ok=True)  # it can be gigabytes, and a full disk is one reason to be here
        raise
    part.replace(path)


def _sound(clip: Clip) -> list[str]:
    """ffmpeg input for the sound of the clip, empty when it has none that can be read."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return []
    start = max(0, clip.start / clip.fps + first_picture_s(clip.path))
    # sound that starts later than that has to be told to wait: in a recording from TV ffmpeg plays it at once
    wait = max(0, first_picture_s(clip.path, "a:0") - start)
    length = (clip.stop - clip.start) / clip.fps  # ffmpeg counts the wait in
    if wait >= length:
        return []
    sound = ["-dts_delta_threshold", f"{wait + 10:.3f}"]  # ffmpeg closes a gap of more than 10 seconds
    sound += [*LOOK_FAR, "-itsoffset", f"{wait:.3f}", "-ss", f"{start + wait:.3f}", "-t", f"{length:.3f}", "-i", clip.path]
    return sound if sound_works(sound) else []


def sound_works(source: list[str]) -> bool:
    """Whether this ffmpeg input has sound that can be read, and written as AAC, which takes only some sets of channels."""
    trial = ["ffmpeg", "-v", "quiet", *source, "-map", "0:a:0", "-c:a", "aac", "-t", "1", "-f", "null", "-"]
    return not subprocess.run(trial, stdin=subprocess.DEVNULL).returncode


def _shirt(match: Match, player: int) -> str:
    return f" #{match.shirt[player]}" if match.shirt[player] else ""


def _drawn(match: Match) -> Iterator[np.ndarray]:
    clip, people = match.clip, match.people
    colours = team_colours(match)
    rows_at, feet = rows_by(people.frame), people.feet
    times = [e.time for e in match.events]
    ball_at = {n: i for i, n in enumerate(match.ball.frame.tolist())}
    empty = _empty_map()
    size = clip.width / 1920
    for n, image in with_progress(ahead(clip.frames()), clip):
        small = empty.copy()
        on_map = False

        def dot(place, colour, radius):
            if np.isnan(place[0]):
                return False
            x, y = ((place + [LENGTH / 2 + 3, WIDTH / 2 + 3]) * MAP_SCALE).round()
            if not (0 <= x < small.shape[1] and 0 <= y < small.shape[0]):
                return False
            cv2.circle(small, (int(x), int(y)), radius + 1, BLACK, -1, cv2.LINE_AA)
            cv2.circle(small, (int(x), int(y)), radius, colour, -1, cv2.LINE_AA)
            return True

        for r in rows_at.get(n, ()):
            who = people.track[r]
            team = match.team[who]
            colour = YELLOW if match.role[who] == REFEREE else colours[team] if team >= 0 else GREY
            x, y = feet[r].round().astype(int).tolist()
            width = int((people.box[r, 2] - people.box[r, 0]) * 0.7)
            for shade, thick in ((BLACK, 5), (colour, 3)):
                cv2.ellipse(image, (x, y), (width, width // 3), 0, -30, 210, shade, max(1, round(thick * size)), cv2.LINE_AA)
            name = "ref" if match.role[who] == REFEREE else f"{team_name(team) or '?'}{who}{_shirt(match, who)}"
            _text(image, name, (x - width // 2, y + round(26 * size)), 0.6 * size, WHITE)
            on_map |= dot(match.place[r], colour, 4)
        if n in ball_at:
            i = ball_at[n]
            x, y = match.ball.xy[i].round().astype(int).tolist()
            # hollow when the ball was not seen in this frame but filled in
            cv2.circle(image, (x, y), round(14 * size), YELLOW, max(1, round(3 * size)), cv2.LINE_AA)
            if match.ball.seen[i]:
                cv2.drawMarker(image, (x, y - round(28 * size)), YELLOW, cv2.MARKER_TRIANGLE_DOWN, round(16 * size), 3)
            on_map |= dot(match.ball_place[i], YELLOW, 2)
        now = n / clip.fps
        recent = match.events[bisect.bisect_right(times, now - EVENT_S) : bisect.bisect_right(times, now)]
        for k, e in enumerate(recent):
            who = f" {team_name(e.team) or ''}{f'{e.player}{_shirt(match, e.player)}' if e.player >= 0 else ''}".rstrip()
            # beside the small pitch: the top corners have the scoreboard and logos of the broadcaster
            _text(image, f"{e.label}{who}", (round(clip.width * 0.615), clip.height - round((40 + 50 * k) * size)), 1.3 * size, WHITE)
        if on_map:
            scale = clip.width * 0.2 / small.shape[1]
            small = cv2.resize(small, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            h, w = small.shape[:2]
            top, left = clip.height - h - round(20 * size), (clip.width - w) // 2
            if top >= 0:
                image[top : top + h, left : left + w] = small
        yield image
