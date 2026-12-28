"""How likely each ball candidate is the ball, from three models, its motion, and the people around it."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

SAME_PX = 14.0  # candidates of different models this close are one; pixels are for a 1920 wide frame
TOP = 15  # candidates kept per frame
REACH = 6  # frames to look back and ahead for the same ball
START = 3  # its speed is guessed from this many frames around
RATE = 25  # frames per second of the clips below; speeds are in pixels per frame at this rate
FASTEST = 45.0  # the camera's own movement taken out
BLOCK = 32  # frames at a time

# A scoreboard or logo can have a spot that looks like a ball. It stays where it is on the screen while the camera moves,
# above everyone's head. Lower down, a camera that follows the ball keeps the real one in one place
SPOT_PX = 8.0  # one model draws a heatmap, and its places shake by 5
PANNED_PX = 20.0  # what the camera moved the ground by, half a second away
SPOT_SEEN = 0.25  # in this share of the frames up to half a second away; letters are only seen now and then
SPOT_S = 1.0  # so long in all
SPOT_SHARE = 0.5  # and so much of what is seen there
SPOT_TIMES = 3  # and again so many times, 5 seconds apart: a camera can follow a real ball for a moment
SPOT_OFTEN = 0.02  # or, in a long video, in this share of all 5 second stretches

# One number per clue, in the order of _clues. Fitted by logistic regression on 19 labelled clips of 6 matches.
WEIGHTS = np.array(
    [0.188, 0.095, -0.349, 2.526, 1.867, -1.39, 0.116, 12.783, -4.223, 0.352, 0.097, 0.006, 0.412, -2.63, -0.705, 0.22]
)
OFFSET = -4.17


@dataclass
class Seen:
    """What one frame shows that helps to tell the ball from everything else."""

    ball: np.ndarray  # (n, 5) x, y and the score of each model, 0 where that model saw nothing
    people: np.ndarray  # (m, 4) boxes
    motion: np.ndarray  # 3x3, takes a pixel of the frame before to this one


def merge(found: list[np.ndarray], scale: float) -> np.ndarray:
    """One list from the (x, y, score) lists of the models. The place comes from the first model that has it."""
    rows = [(x, y, s, i) for i, one in enumerate(found) for x, y, s in one]
    # the third model draws a heatmap: its scores are good, its places less exact
    rows.sort(key=lambda r: -(r[2] + (r[3] < 2)))
    kept = []
    for x, y, s, i in rows:
        near = next((k for k in kept if np.hypot(k[0] - x, k[1] - y) < SAME_PX * scale), None)
        if near is None:
            near = [x, y] + [0.0] * len(found)
            kept.append(near)
        near[2 + i] = max(near[2 + i], s)
    # the first model is the best one, so it counts double here
    kept.sort(key=lambda k: -max(2 * k[2], *k[3:]))
    return np.array(kept[:TOP]).reshape(-1, 2 + len(found))


def weigh(seen: dict[int, Seen], cuts: list[int], width: int, rate: float) -> dict[int, np.ndarray]:
    """(x, y, chance to be the ball) per candidate."""
    frames = sorted(seen)
    shot = np.searchsorted(cuts, frames, side="right")
    seen = dict(zip(frames, _without_graphics([seen[n] for n in frames], shot, width / 1920, rate)))
    clues = _clues([seen[n] for n in frames], shot, width / 1920, RATE / rate)
    return {
        n: np.column_stack([seen[n].ball[:, :2], 1 / (1 + np.exp(-(c @ WEIGHTS + OFFSET)))]) for n, c in zip(frames, clues)
    }


def _without_graphics(seen: list[Seen], shot: np.ndarray, scale: float, rate: float) -> list[Seen]:
    """The same, without what is only a spot in a scoreboard or logo."""
    half = round(rate / 2)
    places, stuck, when = [], [], []  # of what is seen while the camera moves
    for a in range(half, len(seen) - half):
        one, before = seen[a].ball[:, :2], range(a - half, a)
        if not len(one) or shot[a - half] != shot[a + half]:
            continue
        ground = np.eye(3)
        for m in before:
            ground = seen[m + 1].motion @ ground
        old = np.column_stack([one, np.ones(len(one))]) @ np.linalg.inv(ground).T
        panned = _above_all(seen[a]) & (np.hypot(*(old[:, :2] / old[:, 2:] - one).T) >= PANNED_PX * scale)
        if not panned.any():
            continue
        others = [seen[m].ball[:, :2] for m in (*before, *range(a + 1, a + half + 1))]
        stays = sum((np.abs(one[:, None] - o).max(2) < SPOT_PX * scale).any(1) for o in others if len(o))
        places.append(one[panned])
        when.append(np.full(panned.sum(), a))
        stuck.append(np.broadcast_to(stays, len(one))[panned] >= 2 * half * SPOT_SEEN)
    if not places:
        return seen
    places, stuck, when = np.concatenate(places), np.concatenate(stuck), np.concatenate(when)
    spots = []
    while stuck.any():
        cells, count = np.unique(np.round(places[stuck] / (SPOT_PX * scale)), axis=0, return_counts=True)
        spot = cells[count.argmax()] * SPOT_PX * scale
        near = np.abs(places - spot).max(1) < 2 * SPOT_PX * scale
        if stuck[near].sum() < SPOT_S * rate:
            break
        times, last = 0, -np.inf
        for a in when[near & stuck]:
            if a - last >= 5 * rate:
                times, last = times + 1, a
        if stuck[near].mean() >= SPOT_SHARE and times >= max(SPOT_TIMES, SPOT_OFTEN * len(seen) / (5 * rate)):
            spots.append(spot)
        places, stuck, when = places[~near], stuck[~near], when[~near]
    if not spots:
        return seen
    spots = np.array(spots)
    clean = []
    for one in seen:
        away = np.abs(one.ball[:, None, :2] - spots).max(2).min(1) >= 2 * SPOT_PX * scale
        clean.append(Seen(one.ball[away | ~_above_all(one)], one.people, one.motion))
    return clean


def _above_all(one: Seen) -> np.ndarray:
    return one.ball[:, 1] < (one.people[:, 1].min() if len(one.people) else -np.inf)


def _clues(seen: list[Seen], shot: np.ndarray, scale: float, apart: float) -> list[np.ndarray]:
    chain, speed, still = _chains(seen, shot, scale, apart)
    clues = []
    for i, one in enumerate(seen):
        n, score = len(one.ball), one.ball[:, 2:]
        logit = np.log(np.clip(score, 1e-3, 0.999) / (1 - np.clip(score, 1e-3, 0.999)))
        height, inside, away, above = _near_people(one)
        clues.append(
            np.column_stack(
                [
                    np.where(score > 0, logit, 0),
                    score > 0,
                    (score > 0).sum(1) > 1,
                    chain[i, :n],
                    still[i, :n],
                    np.log1p(speed[i, :n]),
                    chain[i, :n] * np.minimum(speed[i, :n], 10),
                    inside & (height < 0.25),  # a head
                    inside & (height > 0.75),  # a foot, or the ball at it
                    inside,
                    np.minimum(away, 6),
                    np.minimum(above, 6),  # street lamps and floodlights look like balls
                ]
            ).astype(float)
        )
    return clues


def _near_people(one: Seen):
    """Per candidate: how far down someone's box it is, whether it is in one, how far from the nearest feet, how far above all."""
    n = len(one.ball)
    if not n or not len(one.people):
        return np.full(n, -1.0), np.zeros(n, bool), np.zeros(n), np.zeros(n)
    x, y = one.ball[:, 0, None], one.ball[:, 1, None]
    x1, y1, x2, y2 = one.people.T
    tall = y2 - y1
    down = (y - y1) / tall
    inside = (x > x1 - 2) & (x < x2 + 2) & (down > -0.05) & (down < 1.1)
    away = np.hypot(x - (x1 + x2) / 2, y - y2) / tall
    above = np.maximum(0, y1.min() - y[:, 0]) / np.median(tall)
    return np.where(inside, down, np.inf).min(1), inside.any(1), away.min(1), above


def _chains(seen: list[Seen], shot: np.ndarray, scale: float, apart: float):
    """Is there something at the same steady speed in the frames around? A ball leaves a trail, a white sock does not.

    Per candidate: how much of the best trail is there (0 to 1), its speed, and the same for something that lies still.
    `apart` is the time between two pictures, in frames at RATE.
    """
    count = len(seen)
    xy = np.full((count, TOP, 2), np.inf, np.float32)
    score = np.zeros((count, TOP), np.float32)
    for i, one in enumerate(seen):
        xy[i, : len(one.ball)] = one.ball[:, :2] / scale
        score[i, : len(one.ball)] = one.ball[:, 2:].max(1) ** 0.5 if len(one.ball) else 0
    rescale = np.diag([1 / scale, 1 / scale, 1])
    step = np.array([rescale @ one.motion @ np.linalg.inv(rescale) for one in seen]).reshape(-1, 3, 3)
    back = np.linalg.inv(step)
    chain, speed, still = (np.zeros((count, TOP), np.float32) for _ in range(3))

    def follow(a: int) -> None:
        here = np.arange(a, min(a + BLOCK, count))
        around = {}  # distance in frames -> places of its candidates, moved to where the camera looks now
        for way in (-1, 1):
            move = np.tile(np.eye(3), (len(here), 1, 1))
            for d in range(1, REACH + 1):
                m = here + way * d
                ok = (m >= 0) & (m < count)
                m = np.clip(m, 0, count - 1)
                ok &= shot[m] == shot[here]
                move = move @ (step[np.clip(m + 1, 0, count - 1)] if way < 0 else back[m])
                places = np.einsum("fij,fkj->fki", move[:, :2, :2], np.nan_to_num(xy[m], posinf=1e6)) + move[:, None, :2, 2]
                places[~ok] = np.inf
                places[np.isinf(xy[m, :, 0])] = np.inf
                around[way * d] = places.astype(np.float32), np.where(ok[:, None], score[m], 0)
        for k in range(TOP):
            now = xy[here, k]  # (frames, 2)
            used = np.isfinite(now[:, 0])
            if not used.any():
                break
            now = np.where(used[:, None], now, 0)
            guess = [np.zeros((len(here), 1, 2), np.float32)]
            guess += [(around[d][0] - now[:, None]) / d for d in range(-START, START + 1) if d]
            guess = np.concatenate(guess, 1)
            pace = np.hypot(guess[..., 0], guess[..., 1])
            guess = np.where((pace < FASTEST * apart)[..., None], guess, 0)
            total = np.zeros(guess.shape[:2], np.float32)
            for d, (places, strength) in around.items():
                want = now[:, None] + guess * d
                off = np.hypot(places[:, None, :, 0] - want[..., 0, None], places[:, None, :, 1] - want[..., 1, None])
                total += np.where(off < 5 + abs(d), strength[:, None], 0).max(2)
            total /= 2 * REACH
            best = total.argmax(1)
            row = np.arange(len(here))
            chain[here, k] = np.where(used, total[row, best], 0)
            speed[here, k] = np.where(used, np.hypot(*guess[row, best].T) / apart, 0)
            still[here, k] = np.where(used, total[:, 0], 0)

    with ThreadPoolExecutor() as threads:
        list(threads.map(follow, range(0, count, BLOCK)))
    return chain, speed, still


