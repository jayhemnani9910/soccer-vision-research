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
MAX_GAP_S = 1.3  # never interpolate over a longer hole than this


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
        # with one or two fits there is no telling which one is wrong
        jump = np.linalg.norm(cameras - np.median(cameras, axis=0), axis=1) if len(frames) > 2 else np.zeros(len(frames))
        kept.update({n: fits[n] for n, j in zip(frames, jump) if j <= MAX_JUMP})
    return kept


def fill_between(fits: dict[int, Fit], clip: Clip, cuts: list[int]) -> dict[int, np.ndarray]:
    """A matrix for every frame that lies close to good fits in the same shot."""
    full = {n: f.matrix for n, f in fits.items()}
    known = sorted(fits)
    for a, b in zip(known, known[1:]):
        if (b - a) / clip.fps > MAX_GAP_S or bisect.bisect_right(cuts, a) != bisect.bisect_right(cuts, b):
            continue
        for n in range(a + clip.step, b, clip.step):
            t = (n - a) / (b - a)
            # the matrices are in metres and pixels, so a slow camera move is close to linear
            full[n] = (1 - t) * fits[a].matrix + t * fits[b].matrix
    return full


def to_pitch(matrix: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Pixels on the ground to pitch metres; nan for pixels above the horizon."""
    points = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(matrix).T
    with np.errstate(divide="ignore", invalid="ignore"):
        metres = points[:, :2] / points[:, 2:]
    ahead = points[:, 2] > 0
    return np.where(ahead[:, None], metres, np.nan)
