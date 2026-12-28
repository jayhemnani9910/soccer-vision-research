"""From pixels to places on the pitch.

Positions are metres from the centre spot: x runs along the pitch (-52.5 to 52.5, left goal to
right goal as seen on screen), y across it (-34 is the far touchline, 34 the near one).
"""

import bisect
from dataclasses import dataclass

import numpy as np

from .video import Clip

LENGTH, WIDTH = 105.0, 68.0  # the camera fit assumes a pitch of this size
MAX_JUMP = 30.0  # metres; a match camera turns but stays where it is, so a fit that moves it is wrong
MAX_GAP_S = 10.0  # a hole between two fits up to this long is filled in (measured: 1.0 m off then, 1.6 m at 10 to 14)
MAX_CARRY_S = 2.0  # with a fit on one side only, it is trusted this long: it drifts about half a metre a second


@dataclass
class Fit:
    matrix: np.ndarray  # 3x3, pitch metres to pixels
    camera: np.ndarray  # where the camera stands, metres
    error: float  # pixels between fitted and seen markings


def steady(fits: dict[int, Fit], cuts: list[int]) -> dict[int, Fit]:
    """Leave out fits that put the camera somewhere else than the rest of the same shot does."""
    shots: dict[int, list[int]] = {}
    for n in sorted(fits):
        shots.setdefault(bisect.bisect_right(cuts, n), []).append(n)
    kept = {}
    for frames in shots.values():
        cameras = np.array([fits[n].camera for n in frames])
        jump = np.linalg.norm(cameras - np.median(cameras, axis=0), axis=1)
        if len(frames) == 2:  # no telling which one is wrong, so neither is used when they are far apart
            jump *= 2
        kept.update({n: fits[n] for n, j in zip(frames, jump) if j <= MAX_JUMP})
    return kept


def fill_between(fits: dict[int, Fit], clip: Clip, cuts: list[int], moves: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """A matrix for every frame that lies close to good fits in the same shot.

    `moves` takes a pixel of the frame before to this one, so a fit can be carried from frame to frame.
    """
    before, after = _carry(fits, clip.numbers, cuts, moves), _carry(fits, clip.numbers[::-1], cuts, moves)
    full = {}
    for n in clip.numbers:
        (a, first), (b, last) = before.get(n, (np.inf, None)), after.get(n, (np.inf, None))
        if min(a, b) == 0:
            full[n] = fits[n].matrix
        elif (a + b) / clip.rate <= MAX_GAP_S:
            full[n] = (b * first + a * last) / (a + b)
        elif min(a, b) / clip.rate <= MAX_CARRY_S:
            full[n] = first if a < b else last
    return full


def _carry(fits: dict[int, Fit], frames: range, cuts: list[int], moves: dict[int, np.ndarray]) -> dict:
    """For each frame, how many frames ago the last fit was, and what became of it since."""
    carried, cuts, still = {}, set(cuts), np.eye(3)
    for n in frames:
        last = n - frames.step
        if n in fits:
            carried[n] = 0, fits[n].matrix
        elif last in carried and max(n, last) not in cuts:
            ago, matrix = carried[last]
            matrix = moves.get(n, still) @ matrix if frames.step > 0 else np.linalg.inv(moves.get(last, still)) @ matrix
            carried[n] = ago + 1, matrix
    return carried


def to_pitch(matrix: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Pixels on the ground to pitch metres; nan for pixels above the horizon."""
    points = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(matrix).T
    with np.errstate(divide="ignore", invalid="ignore"):
        metres = points[:, :2] / points[:, 2:]
    ahead = points[:, 2] > 0
    return np.where(ahead[:, None], metres, np.nan)
