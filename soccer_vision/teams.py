"""Split players into two teams by shirt colour, and repair tracks that jumped between players."""

import numpy as np
from scipy.ndimage import uniform_filter1d

from .detect import ROLES
from .track import People, rows_by

PLAYER, GOALKEEPER, REFEREE = range(3)
MIN_PIECE_S = 0.4  # a shorter run of the other colour is noise, not another person
LIGHTNESS = 0.5  # shadows change lightness more than colour
ODD_SHIRT = 0.45  # further from both teams than this share of the gap between them: not a team shirt
ASIDE = 0.25  # a crop with both teams in it falls between the two colours, not to the side of them
BEYOND = 1 / 3  # a shirt can look more strongly coloured than its team's average, so that counts less


def _scaled(shirts: np.ndarray) -> np.ndarray:
    return shirts * [LIGHTNESS, 1, 1]


def runs(labels: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) of every run of equal labels."""
    edges = np.flatnonzero(np.diff(labels)) + 1
    return list(zip([0, *edges], [*edges, len(labels)]))


def team_colours(people: People, rate: float) -> np.ndarray | None:
    """Lab colour of each team's shirts, or None when there are too few players to tell."""
    from sklearn.cluster import KMeans

    use = (people.role == PLAYER) & ~np.isnan(people.shirt[:, 0])
    # one sample per track and second: enough boxes to be steady, short enough to hold one person
    second = people.frame // max(1, round(rate))
    if not use.any():
        return None
    shirts = people.shirt[use]
    pieces = rows_by(people.track[use].astype(np.int64) * (second.max() + 1) + second[use]).values()
    if len(pieces) < 4:
        return None
    samples = [np.median(shirts[rows], axis=0) for rows in pieces]
    weights = [len(rows) for rows in pieces]
    fit = KMeans(2, n_init=10, random_state=0).fit(_scaled(np.array(samples)), sample_weight=weights)
    centres = fit.cluster_centers_ / [LIGHTNESS, 1, 1]
    if np.linalg.norm(_scaled(centres[0] - centres[1])) < 1:
        return None
    return centres[np.argsort(centres[:, 0])]  # darker team first, so the order never depends on chance


def split_by_shirt(people: People, colours: np.ndarray, rate: float) -> tuple[People, np.ndarray]:
    """Cut each track where its shirt changes team. Returns the new people and a team (0, 1 or -1) per track id."""
    a, b = _scaled(colours)
    shirts = _scaled(people.shirt)
    # -1 is clearly team 0, +1 clearly team 1
    lean = (np.linalg.norm(shirts - a, axis=1) - np.linalg.norm(shirts - b, axis=1)) / np.linalg.norm(a - b)
    lean = np.nan_to_num(lean)
    window = max(1, round(MIN_PIECE_S * rate) | 1)
    track = np.full(len(people), -1)
    teams = []
    for rows in rows_by(people.track).values():
        if np.isnan(people.shirt[rows, 0]).all():
            track[rows] = len(teams)
            teams.append(-1)
            continue
        side = uniform_filter1d(lean[rows], window, mode="nearest") > 0
        for start, stop in runs(side):
            if stop - start < window and stop - start < len(rows):
                # too short to be a swap: give it to the neighbour
                side[start:stop] = side[start - 1] if start else side[min(stop, len(side) - 1)]
        for start, stop in runs(side):
            track[rows[start:stop]] = len(teams)
            teams.append(int(side[start]))
    people = People(people.frame, track, people.box, people.score, people.role, people.shirt)
    return people, np.array(teams)


def settle_roles(people: People) -> np.ndarray:
    """One role per track id: the one with the highest total score."""
    votes = np.zeros((people.track.max() + 1, len(ROLES)))
    np.add.at(votes, (people.track, people.role), people.score)
    return votes.argmax(axis=1)


def odd_shirts(people: People, colours: np.ndarray) -> np.ndarray:
    """True per track id for people who wear neither team's shirt. The detector often calls them players."""
    a, b = _scaled(colours)
    gap = np.linalg.norm(b - a)
    odd = np.zeros(people.track.max() + 1, bool)
    for t, rows in rows_by(people.track).items():
        shirts = people.shirt[rows]
        shirts = shirts[~np.isnan(shirts[:, 0])]
        if not len(shirts):
            continue
        shirt = _scaled(np.median(shirts, axis=0)) - a
        along = shirt @ (b - a) / gap**2  # 0 is team 0, 1 is team 1
        aside = np.linalg.norm(shirt - along * (b - a)) / gap
        nearest = min(along, 1 - along)
        away = np.hypot(aside, nearest if nearest > 0 else nearest * BEYOND)
        odd[t] = aside > ASIDE and away > ODD_SHIRT
    return odd


def shown_colours(people: People, team: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """Shirt colours for people to look at: from the largest boxes, where the shirt is least mixed with grass."""
    shown = colours.copy()
    height = people.box[:, 3] - people.box[:, 1]
    for t in (0, 1):
        rows = np.flatnonzero((team[people.track] == t) & (people.role == PLAYER) & ~np.isnan(people.shirt[:, 0]))
        if len(rows):
            large = rows[height[rows] >= np.percentile(height[rows], 80)]
            shown[t] = np.median(people.shirt[large], axis=0)
    return shown
