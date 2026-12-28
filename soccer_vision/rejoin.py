"""Join track pieces that are the same person: same team, and reachable on foot in the time between."""

import bisect

import numpy as np

from .teams import may_be_one
from .track import People, rows_by

MAX_GAP_S = 4.0
RUN = 7.0  # metres per second a player may plausibly cover while unseen
SLACK = 1.5  # metres of position error
ENDS = 5  # boxes averaged at each end of a piece


def rejoin(people: People, place: np.ndarray, group: np.ndarray, fps: float, cuts: list[int], shirt=None) -> np.ndarray:
    """New track id for every row. `place` is metres on the pitch, `group` a team-and-role label per track id,
    `shirt` the number on the shirt or 0."""
    shirt = np.zeros_like(group) if shirt is None else shirt
    pieces = rows_by(people.track)
    known = []
    for t, rows in pieces.items():
        first_seen, last_seen = int(people.frame[rows[0]]), int(people.frame[rows[-1]])
        rows = rows[~np.isnan(place[rows, 0])]
        if len(rows):
            first, last = np.median(place[rows[:ENDS]], axis=0), np.median(place[rows[-ENDS:]], axis=0)
            known.append((first_seen, t, first, last_seen, last))
    known.sort(key=lambda piece: piece[0])
    starts = [piece[0] for piece in known]
    options = []
    for _, a, _, stop, left in known:
        lo, hi = bisect.bisect_right(starts, stop), bisect.bisect_right(starts, stop + MAX_GAP_S * fps)
        for start, b, seen, _, _ in known[lo:hi]:
            if group[a] != group[b] or bisect.bisect_right(cuts, stop) != bisect.bisect_right(cuts, start):
                continue
            gap = (start - stop) / fps
            distance = float(np.linalg.norm(seen - left))
            if distance <= SLACK + RUN * gap:
                options.append((distance + gap, a, b))
    # best pairs first; every piece has at most one next and one previous piece
    after, before = {}, {}
    numbers = {t: [shirt[t]] for t in pieces}  # one list for all pieces joined so far
    for _, a, b in sorted(options):
        if a not in after and b not in before and all(may_be_one(m, n) for m in numbers[a] for n in numbers[b]):
            after[a], before[b] = b, a
            numbers[a] += numbers[b]
            for t in [t for t, own in numbers.items() if own is numbers[b]]:
                numbers[t] = numbers[a]
    new = np.full(len(people), -1)
    count = 0
    for t in pieces:
        if t in before:
            continue
        while t is not None:
            new[pieces[t]] = count
            t = after.get(t)
        count += 1
    return new
