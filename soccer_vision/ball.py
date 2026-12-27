"""One path for the ball through all the weak ball candidates of a clip."""

from dataclasses import dataclass

import numpy as np

from .track import People, rows_by

LINK_S = 0.6  # a path may bridge a hole this long
SPEED = 1.2  # fastest believable move, in frame widths per second (camera moves included)
JUMP_COST = 0.5  # full-speed moves cost this much score
HOLE_COST = 0.06  # per frame without a candidate
SKY = 2.0  # this many person-heights above every head is still normal for a high ball
SKY_COST = 0.4  # per person-height above that: street lamps and floodlights look like balls
NEW_PATH_COST = 3.0  # starting somewhere else needs this much evidence


@dataclass
class BallPath:
    frame: np.ndarray
    xy: np.ndarray  # pixels
    score: np.ndarray  # path score of the candidate, 0 for filled frames
    seen: np.ndarray  # False where the position is a straight line between two sightings


def without_lamps(candidates: dict[int, np.ndarray], people: People) -> dict[int, np.ndarray]:
    """Lower the score of candidates far above everyone, and drop those with nothing left."""
    rows_at, kept = rows_by(people.frame), {}
    for n, found in candidates.items():
        if n in rows_at and len(found):
            box = people.box[rows_at[n]]
            up = (box[:, 1].min() - found[:, 1]) / np.median(box[:, 3] - box[:, 1])
            score = found[:, 2] - SKY_COST * np.clip(up - SKY, 0, None)
            found = np.column_stack([found[:, :2], score])[score > 0]
        kept[n] = found
    return kept


def ball_path(candidates: dict[int, np.ndarray], width: int, fps: float, step: int, cuts: list[int]) -> BallPath:
    """Best-scoring path. `candidates` holds (x, y, score) rows per frame number."""
    points = [(n, x, y, s) for n in sorted(candidates) for x, y, s in candidates[n]]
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
    return _fill(p[chain[::-1]], linked_on[chain[::-1]], step)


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
