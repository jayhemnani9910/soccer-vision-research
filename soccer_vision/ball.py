"""One path for the ball through all the weak ball candidates of a clip."""

from dataclasses import dataclass

import numpy as np

LINK_S = 0.6  # a path may bridge a hole this long
SPEED = 1.2  # fastest believable move, in frame widths per second (camera moves included)
JUMP_COST = 0.5  # full-speed moves cost this much score
HOLE_COST = 0.06  # per frame without a candidate
NEW_PATH_COST = 3.0  # starting somewhere else needs this much evidence
LEAST = 0.02  # candidates less likely than this are not looked at
SHOWN = 0.15  # mean score over a second below which the path is only a guess and is left out


@dataclass
class BallPath:
    frame: np.ndarray
    xy: np.ndarray  # pixels
    score: np.ndarray  # path score of the candidate, 0 for filled frames
    seen: np.ndarray  # False where the position is a straight line between two sightings


def ball_path(candidates: dict[int, np.ndarray], width: int, fps: float, step: int, cuts: list[int]) -> BallPath:
    """Best-scoring path. `candidates` holds (x, y, score) rows per frame number."""
    points = [(n, x, y, s) for n in sorted(candidates) for x, y, s in candidates[n] if s >= LEAST]
    if not points:
        return BallPath(np.zeros(0, int), np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool))
    p = np.array(points)
    shot = np.searchsorted(cuts, p[:, 0], side="right")
    total = np.zeros(len(p))
    back = np.full(len(p), -1)
    linked_on = np.zeros(len(p), bool)  # False where the path starts anew, somewhere else
    best, best_at = 0.0, -1  # best finished path among earlier frames
    waiting, waiting_at = 0.0, -1  # the same, including the current frame
    first = 0
    for i, (n, x, y, s) in enumerate(p):
        if i and n != p[i - 1, 0]:
            best, best_at = waiting, waiting_at
        while n - p[first, 0] > LINK_S * fps:
            first += 1
        value, source = max(0.0, best - NEW_PATH_COST), best_at if best > NEW_PATH_COST else -1
        j = np.arange(first, i)
        j = j[(p[j, 0] < n) & (shot[j] == shot[i])]
        if len(j):
            gap = n - p[j, 0]
            pace = np.hypot(p[j, 1] - x, p[j, 2] - y) / (SPEED * width * gap / fps)
            link = total[j] - JUMP_COST * pace**2 - HOLE_COST * (gap / step - 1)
            link[pace > 1] = -np.inf
            k = link.argmax()
            if link[k] > value:
                value, source, linked_on[i] = link[k], j[k], True
        total[i], back[i] = value + s, source
        if total[i] > waiting:
            waiting, waiting_at = total[i], i
    chain, i = [], waiting_at
    while i >= 0:
        chain.append(i)
        i = back[i]
    return _sure(_fill(p[chain[::-1]], linked_on[chain[::-1]], step), round(fps / 2 / step) * step)


def _fill(path: np.ndarray, linked: np.ndarray, step: int) -> BallPath:
    frame, xy, score, seen = [], [], [], []
    for k, (n, x, y, s) in enumerate(path):
        if linked[k]:
            a = path[k - 1]
            for m in range(int(a[0]) + step, int(n), step):
                t = (m - a[0]) / (n - a[0])
                frame.append(m)
                xy.append((1 - t) * a[1:3] + t * np.array([x, y]))
                score.append(0.0)
                seen.append(False)
        frame.append(int(n))
        xy.append(np.array([x, y]))
        score.append(s)
        seen.append(True)
    return BallPath(np.array(frame), np.array(xy), np.array(score), np.array(seen))


def _sure(path: BallPath, half: int) -> BallPath:
    """Leave out stretches with little evidence."""
    total = np.concatenate([[0], np.cumsum(path.score)])
    first, last = np.searchsorted(path.frame, path.frame - half), np.searchsorted(path.frame, path.frame + half, side="right")
    step = np.diff(path.frame).min() if len(path.frame) > 1 else 1
    keep = (total[last] - total[first]) / (2 * half / step + 1) >= SHOWN
    return BallPath(path.frame[keep], path.xy[keep], path.score[keep], path.seen[keep])
