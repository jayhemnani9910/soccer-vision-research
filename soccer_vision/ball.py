"""One path for the ball through all the weak ball candidates of a clip."""

from dataclasses import dataclass

import numpy as np

LINK_S = 0.6  # a path may bridge a hole this long
SPEED = 1.2  # fastest believable move, in frame widths per second (camera moves included)
JUMP_COST = 0.5  # full-speed moves cost this much score
FILL_SPEED = 0.36  # frame widths per second: a faster hole is not filled in (right in 34 of 216 frames, slower in 668 of 1005)
HOLE_COST = 0.06  # per frame without a candidate
NEW_PATH_COST = 3.0  # starting somewhere else in the same shot needs this much evidence, at 25 frames a second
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
    earlier, earlier_at = 0.0, -1  # the same, up to the last cut: there every path ends, so a new one costs nothing
    first = 0
    for i, (n, x, y, s) in enumerate(p):
        if i and n != p[i - 1, 0]:
            best, best_at = waiting, waiting_at
            if shot[i] != shot[i - 1]:
                earlier, earlier_at = waiting, waiting_at
        while n - p[first, 0] > LINK_S * fps:
            first += 1
        cost = NEW_PATH_COST * min(1, fps / step / 25)
        value, source = (best - cost, best_at) if best - cost > earlier else (earlier, earlier_at)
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
    path = _fill(p[chain[::-1]], linked_on[chain[::-1]], step, FILL_SPEED * width / fps)
    return _sure(path, np.array(sorted(candidates)), cuts, round(fps / 2 / step) * step)


def _fill(path: np.ndarray, linked: np.ndarray, step: int, fastest: float) -> BallPath:
    """Add the frames without a ball where the path goes on, as a straight line of at most `fastest` pixels a frame."""
    frame, xy, score, seen = [], [], [], []
    for k, (n, x, y, s) in enumerate(path):
        a = path[k - 1]
        if linked[k] and np.hypot(x - a[1], y - a[2]) <= fastest * (n - a[0]):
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


def _sure(path: BallPath, frames: np.ndarray, cuts: list[int], half: int) -> BallPath:
    """Leave out stretches with little evidence: the mean score over a second, within the shot."""
    shot = np.searchsorted(cuts, path.frame, side="right")
    edges = np.array([frames[0], *cuts, frames[-1] + 1])
    first = np.maximum(path.frame - half, edges[shot])
    last = np.minimum(path.frame + half + 1, edges[shot + 1])  # not included
    total = np.concatenate([[0], np.cumsum(path.score)])
    evidence = total[np.searchsorted(path.frame, last)] - total[np.searchsorted(path.frame, first)]
    keep = evidence >= SHOWN * (np.searchsorted(frames, last) - np.searchsorted(frames, first))
    return BallPath(path.frame[keep], path.xy[keep], path.score[keep], path.seen[keep])
