"""Split players into two teams by shirt colour, and repair tracks that jumped between players."""

import numpy as np
from scipy.ndimage import uniform_filter1d

from .detect import ROLES
from .track import People, rows_by

PLAYER, GOALKEEPER, REFEREE = range(3)
MIN_PIECE_S = 0.4  # a shorter run of the other colour is noise, not another person
LIGHTNESS = 0.4  # shadows change lightness more than colour
ODD_SHIRT = 0.45  # further from both teams than this share of the gap between them: not a team shirt
OWN_SHIRT = 0.25  # this close to a team's colour it is that team's shirt
CLOSE_TEAMS = 50  # teams closer than this do not make the two limits above any tighter
APART = 25  # two teams are at least this different (measured: 45 and up); one team alone mostly splits at 11 to 26
SMALL_TEAM = 0.2  # of all shirts seen (measured: 0.34 and up); one odd person among eight has 0.1
MISTAKEN = 0.1  # the detector calls more than this share of a team's boxes referees: do not believe it there
ASIDE = 0.25  # a crop with both teams in it falls between the two colours, not to the side of them
BEYOND = 1 / 3  # a shirt can look more strongly coloured than its team's average, so that counts less
COLOURED = 15  # with less colour than this a shirt is white, grey or black and has no hue
NUMBER_SEEN = 1.0  # the chances of a number, added up over all looks at one shirt
NUMBER_KNOWN = 0.6  # enough for a number that this team surely has. With all real numbers given, it added 34 to 192 in the clips, 30 of them right
KNOWN_TIMES = 10  # so many pieces of one team must surely have a number: only a long video gets there
NUMBER_AGREED = 0.7  # its share of all numbers read there; then 95% were right in 16 labelled clips
SAME_HUE = np.cos(np.radians(20))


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
    if np.bincount(fit.labels_, weights=weights).min() < SMALL_TEAM * sum(weights):
        return None  # one team, and a referee or keeper in another shirt
    centres = fit.cluster_centers_ / [LIGHTNESS, 1, 1]
    if np.linalg.norm(fit.cluster_centers_[0] - fit.cluster_centers_[1]) < APART:
        return None  # one kind of shirt, split by chance
    return centres[np.argsort(centres[:, 0])]  # darker team first, so the order never depends on chance


def split_by_shirt(people: People, colours: np.ndarray, rate: float) -> tuple[People, np.ndarray]:
    """Cut each track where its shirt changes team. Returns the new people and a team (0, 1 or -1) per track id."""
    a, b = _scaled(colours)
    shirts = _scaled(people.shirt)
    # -1 is clearly team 0, +1 clearly team 1
    lean = (np.linalg.norm(shirts - a, axis=1) - np.linalg.norm(shirts - b, axis=1)) / np.linalg.norm(a - b)
    window = max(1, round(MIN_PIECE_S * rate) | 1)
    track = np.full(len(people), -1)
    teams = []
    for rows in rows_by(people.track).values():
        if np.isnan(people.shirt[rows, 0]).all():
            track[rows] = len(teams)
            teams.append(-1)
            continue
        # where the shirt cannot be seen, it is the one seen before and after
        own, seen = lean[rows], ~np.isnan(lean[rows])
        own = np.interp(np.arange(len(rows)), np.flatnonzero(seen), own[seen])
        side = uniform_filter1d(own, window, mode="nearest") > 0
        while len(pieces := runs(side)) > 1:
            start, stop = min(pieces, key=lambda piece: piece[1] - piece[0])
            if stop - start >= window:
                break
            side[start:stop] = ~side[start:stop]  # too short to be a swap: give it to its neighbours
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


def _no_stronger(shirt: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """The shirt with no more colour than a team of the same hue. Near the camera there is no grass mixed in,
    so a blue shirt is much bluer there than its team is on average."""
    hue = shirt[1:] - 128
    strength = np.linalg.norm(hue)
    for team in colours[:, 1:] - 128:
        own = np.linalg.norm(team)
        if COLOURED < own < strength and hue @ team > SAME_HUE * own * strength:
            return np.array([shirt[0], *(128 + hue * own / strength)])
    return shirt


def judge_shirts(people: People, colours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per track id: clearly in neither team's shirt, and clearly in one of them. Both can be False."""
    a, b = _scaled(colours)
    gap = np.linalg.norm(b - a)
    unit = max(gap, CLOSE_TEAMS)
    odd, own = np.zeros((2, people.track.max() + 1), bool)
    for t, rows in rows_by(people.track).items():
        shirts = people.shirt[rows]
        shirts = shirts[~np.isnan(shirts[:, 0])]
        if not len(shirts):
            continue
        shirt = _scaled(_no_stronger(np.median(shirts, axis=0), colours)) - a
        along = shirt @ (b - a) / gap**2  # 0 is team 0, 1 is team 1
        aside = np.linalg.norm(shirt - along * (b - a)) / unit
        nearest = min(along, 1 - along) * gap / unit
        away = np.hypot(aside, nearest if nearest > 0 else nearest * BEYOND)
        odd[t] = aside > ASIDE and away > ODD_SHIRT
        own[t] = away < OWN_SHIRT
    return odd, own


def taken_for_referees(people: People, team: np.ndarray, own: np.ndarray) -> np.ndarray:
    """True for a team whose shirt the detector keeps mistaking for a referee's, as it does with yellow."""
    mistaken = np.zeros(2, bool)
    for t in (0, 1):
        rows = own[people.track] & (team[people.track] == t)
        mistaken[t] = rows.any() and (people.role[rows] == REFEREE).mean() > MISTAKEN
    return mistaken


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


def sure_number(read: np.ndarray, known: np.ndarray | None = None) -> int:
    """The number that some looks at one shirt agree on, 0 when they do not. Of `known` numbers of the team less is asked."""
    total = np.bincount(read[:, 0].astype(int), read[:, 1], minlength=100)
    if known is not None:
        # others are mostly misread, but one that was seen better can be a number that is not known yet
        other = ~np.isin(np.arange(100), known)
        if total.argmax() in np.flatnonzero(other):
            return 0
        total[other] = 0
    best = int(total.argmax())
    others = sum(total[n] for n in np.flatnonzero(total) if n != best and not (n < best and may_be_one(n, best)))
    return best if total[best] >= (NUMBER_SEEN if known is None else NUMBER_KNOWN) and total[best] >= NUMBER_AGREED * (total[best] + others) else 0


def may_be_one(a: int, b: int) -> bool:
    """Whether two readings can be of one shirt: not known, the same, or one is a digit of the other, seen from the side."""
    return not a or not b or a == b or (min(a, b) < 10 and str(min(a, b)) in str(max(a, b)))
