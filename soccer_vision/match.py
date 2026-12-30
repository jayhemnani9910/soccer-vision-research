"""Put the separate results together: who is who, where the ball is, and who did what."""

import bisect
import math
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .ball import LEAST, BallPath, ball_path
from .ground import LENGTH, WIDTH, Fit, fill_between, steady, to_pitch
from .rejoin import rejoin
from .teams import GOALKEEPER, PLAYER, REFEREE, judge_shirts, settle_roles, shown_colours
from .teams import split_by_shirt, sure_number, taken_for_referees, team_colours
from .track import People, rows_by
from .video import Clip

if TYPE_CHECKING:  # spot.py loads torch, which showing a saved result does not need
    from .spot import Hit

OUTSIDE = 4.0  # metres beyond the lines; people who stay further out are staff or crowd
FAR_OUTSIDE = 10.0  # a single position further out than this is a mistake
SPARE = 1.0  # a ball that lies still this far outside the lines is a spare one; none was in play in 16 labelled clips
STILL_M = 1.0  # in half a second
AT_FEET = 2.0  # metres; the camera can be placed a little wrong, so a ball by a player, a corner flag or in the goal stays
AT_FLAG = 3.5
GOAL = np.array([2.5, 4.5])  # metres behind the line and to each side
SMOOTH_S = 0.24  # to each side; on labelled clips steps faster than anyone runs went from 5.7% to 0.7%
MIN_TRACK_S = 0.4  # shorter tracks are mostly false boxes
NEAR = 0.6  # the ball is at someone's feet within this many of their own heights
CLEAR = 1.5  # the second nearest person must be this many times further away
KEEPER_ZONE = 18.0  # metres from the middle of the goal
NO_KEEPER = 45.0  # further out than any goalkeeper; a coach in a black suit looks like one in a black shirt
CLOSEST = 0.5  # a goalkeeper is the person closest to the goal at least this share of the time,
CLOSEST_ALIKE = 0.8  # or this share, for this many seconds, when the shirt looks like a team's
ALIKE_S = 2.0
EVER_CLOSEST = 0.1  # in 16 labelled clips goalkeepers were closest 0.2 of the time and more, referees never
AT_GOAL = 9.0  # metres from the middle of the goal; in the same clips no referee stayed this near
SAME_SHIRT = 8.0  # Lab distance between two looks at one shirt; 3 was measured
KEEPERS_APART = 40.0  # Lab distance between the shirts of the two goalkeepers
SAME_KEEPER = 25.0  # closer than this to one of them; then 98% and more were right in two whole matches
LIGHT_COUNTS = 0.5  # how much a difference in brightness counts in that, next to one in colour
KEEPERS_SURE = 0.75  # and for each of the two, how the players stand must agree with the shirt this often
SIDE_WINDOW_S = 120  # teams change ends at half-time, so only look this far around
ONE_HALF = 15.0  # metres; with the people in view this far to one side, a shot is at the goal there
WIDE_PEOPLE = 6  # with fewer people in view it is a close-up, where events cannot be told
SAME_MOMENT_S = 0.2  # two labels this close together are two names for one event

MIN_SCORE = 0.3  # the default of the network's author
# The network also knows out, block, tackle and goal, but scores badly on them in its author's own test
SHOWN = {"pass", "drive", "high pass", "header", "cross", "throw-in", "shot", "free kick"}
PASSES = ("pass", "high pass", "cross")
HELD_S = 0.8  # how far back to look for who passed
# The parts of a pass, in seconds from it. Each counts the same: a side can have the ball for long before it, or win it
# at the last moment, and mostly a team-mate gets it. On labelled passes, weights fitted to the parts came out equal
PARTS = ((-2.4, -0.88), (-0.88, -0.32), (-0.32, -0.04), (0.32, 2.4))
FEW_S = 0.12  # with the ball for no longer than this, a team hardly counts in a part
CLOSE_CALL = 0.5  # of the 4 that all parts add up to; with no more than this between the teams, neither is named
HEADER_S = 0.16  # how far around its time to look for who headed the ball
HEADED = 0.35  # the ball is this near to a head, in heights of that person
HEAD = 0.1  # where the head is in a box, from the top
KICK_S = 0.08  # a pass is timed this exactly, and just after it the ball can be nearer to someone else


@dataclass
class Event:
    time: float
    label: str
    score: float
    team: int  # -1 when not known
    player: int  # -1 when not known
    x: float  # metres, where the player stood, or else the ball; nan when not known
    y: float
    goal_x: float  # the goal line this team attacks, nan when not known


@dataclass
class Match:
    clip: Clip
    cuts: list[int]
    people: People  # `track` is the player number
    place: np.ndarray  # metres on the pitch per row of people, nan when not known
    role: np.ndarray  # per player number
    team: np.ndarray  # per player number: 0, 1, or -1
    shirt: np.ndarray  # per player number: the number on the shirt, 0 when not known
    colours: np.ndarray | None  # Lab shirt colour of team 0 and 1, for showing
    on_pitch: list[int]  # frames where the camera could be placed
    ball: BallPath
    ball_place: np.ndarray
    holder: dict[int, tuple[int, int]]  # frame number -> (player number, team) at the ball, -1 when not known
    events: list[Event]


def assemble(
    clip: Clip,
    people: People,
    cuts: list[int],
    candidates: dict[int, np.ndarray],
    fits: dict[int, Fit],
    hits: "list[Hit]",
    moves: dict[int, np.ndarray] = {},
    read: np.ndarray | None = None,
) -> Match:
    """`read` has the number on the shirt and its chance per row of people."""
    read = np.zeros((len(people), 2)) if read is None else read
    cameras = fill_between(steady(fits, cuts), clip, cuts, moves)
    colours = team_colours(people, clip.fps)
    if len(people) and colours is not None:
        people, team = split_by_shirt(people, colours, clip.rate)
        role = settle_roles(people)
    else:
        _, track = np.unique(people.track, return_inverse=True)
        people = People(people.frame, track, people.box, people.score, people.role, people.shirt)
        role = settle_roles(people) if len(people) else np.zeros(0, int)
        team = np.full(len(role), -1)
    place = locate(people.frame, people.feet, cameras)
    if colours is not None:
        odd, own = judge_shirts(people, colours)
        role = np.where(own & taken_for_referees(people, team, own)[team], PLAYER, role)
        role, team = _odd_roles(people, place, role, odd, clip.rate), np.where(odd, -1, team)
    people, place, role, team, shirt = _join(people, place, role, team, read, clip, cuts)
    if colours is not None:
        colours = shown_colours(people, team, colours)
    ends = Ends(people, place, role, team, colours, cuts, clip.fps)
    team = _keeper_teams(people, place, role, team, ends)
    candidates = _with_people(candidates, people, cuts)
    ball = ball_path(_without_spare_balls(candidates, cameras, people, place, clip, cuts), clip.width, clip.fps, clip.step, cuts)
    # a ball in the air is seen against ground further away, often outside the pitch
    ball_place = _inside(locate(ball.frame, ball.xy, cameras), OUTSIDE)
    place = _smooth(people, _inside(place, FAR_OUTSIDE), clip)
    match = Match(clip, cuts, people, place, role, team, shirt, colours, sorted(cameras), ball, ball_place, {}, [])
    match.holder = _near_ball(match)
    match.events = _events(match, hits, ends)
    return match


def crowded_share(match: Match) -> float:
    """Share of frames in which more than 11 people are said to be in one team."""
    team = match.team[match.people.track]
    crowded = [np.unique(match.people.frame[team == t], return_counts=True) for t in (0, 1)]
    return len(np.unique(np.concatenate([frames[count > 11] for frames, count in crowded]))) / len(match.clip.numbers)


def locate(frame: np.ndarray, pixels: np.ndarray, cameras: dict[int, np.ndarray]) -> np.ndarray:
    place = np.full((len(frame), 2), np.nan)
    for n, rows in rows_by(frame).items():
        if n in cameras:
            place[rows] = to_pitch(cameras[n], pixels[rows])
    return place


def _with_people(candidates, people, cuts: list[int]) -> dict[int, np.ndarray]:
    """A shot of the crowd, a coach's face or a title has no ball, only things that look like one."""
    shots = set(np.searchsorted(cuts, people.frame, side="right").tolist())
    return {n: found for n, found in candidates.items() if bisect.bisect_right(cuts, n) in shots}


def _without_spare_balls(candidates, cameras, people, places, clip: Clip, cuts: list[int]) -> dict[int, np.ndarray]:
    """Many grounds have spare balls all around the pitch, and they look exactly like the ball."""
    place = {n: to_pitch(cameras[n], found[:, :2]) for n, found in candidates.items() if n in cameras and len(found)}
    half, near, kept = max(1, round(clip.rate / 2)) * clip.step, 2 * clip.step, dict(candidates)
    rows_at, corner = rows_by(people.frame), np.array([LENGTH / 2, WIDTH / 2])
    for n, here in place.items():
        spare = (np.abs(here) > [LENGTH / 2 + SPARE, WIDTH / 2 + SPARE]).any(axis=1)
        if not spare.any():
            continue
        spare &= np.linalg.norm(np.abs(here) - corner, axis=1) > AT_FLAG
        spare &= (np.abs(here) - [LENGTH / 2, 0] > GOAL).any(axis=1)
        feet = places[rows_at.get(n, [])]
        spare &= ~(np.linalg.norm(here[:, None] - feet, axis=2) < AT_FEET).any(axis=1)
        sides = 0
        for middle in (n - half, n + half):
            if not spare.any() or bisect.bisect_right(cuts, middle) != bisect.bisect_right(cuts, n):
                continue
            there = [place[m] for m in range(middle - near, middle + near + 1, clip.step) if m in place]
            if there:
                sides += 1
                spare &= (np.linalg.norm(here[:, None] - np.concatenate(there), axis=2) < STILL_M).any(axis=1)
        # with nothing else in view it may be the ball after all
        if sides and (candidates[n][~spare, 2] >= LEAST).any():
            kept[n] = candidates[n][~spare]
    return kept


def _inside(place: np.ndarray, margin: float) -> np.ndarray:
    """The same places, with nan for those too far outside the lines."""
    with np.errstate(invalid="ignore"):
        inside = (np.abs(place) <= [LENGTH / 2 + margin, WIDTH / 2 + margin]).all(axis=1)
    return np.where(inside[:, None], place, np.nan)


def _smooth(people: People, place: np.ndarray, clip: Clip) -> np.ndarray:
    """Everyone's path without the jumps of a box that loses its feet for a moment: a running median, then a mean."""
    half, smooth = max(1, round(SMOOTH_S * clip.rate)), place.copy()
    for rows in rows_by(people.track).values():
        at = (people.frame[rows] - people.frame[rows[0]]) // clip.step
        path = np.full((at[-1] + 1 + 2 * half, 2), np.nan)
        path[at + half] = place[rows]
        near = np.sort(_both_sides(path, half), axis=-1)  # nan goes last
        middle = np.isfinite(near).sum(axis=-1, keepdims=True) // 2  # the count is odd, or 0
        path[half:-half] = np.take_along_axis(near, middle, -1)[..., 0]
        near = _both_sides(path, half)
        smooth[rows] = (np.nansum(near, axis=-1) / np.maximum(np.isfinite(near).sum(axis=-1), 1))[at]
    return np.where(np.isnan(place), np.nan, smooth)


def _both_sides(path: np.ndarray, half: int) -> np.ndarray:
    """The places around each frame. One without its mirror image is left out, or whoever runs would seem to lag."""
    near = sliding_window_view(path, 2 * half + 1, axis=0)
    near = np.where(np.isnan(near[..., ::-1]), np.nan, near)
    return np.where(np.isnan(near[..., half : half + 1]), np.nan, near)


def _odd_roles(people, place, role, odd, rate):
    """Goalkeepers are the people closest to a goal. Others in neither team's shirt are referees."""
    from_goal = np.hypot(LENGTH / 2 - np.abs(place[:, 0]), place[:, 1])
    from_goal = np.where(np.isnan(from_goal), np.inf, from_goal)
    closest = np.zeros(len(people), bool)
    for rows in rows_by(people.frame).values():
        for end in (place[rows, 0] < 0, place[rows, 0] > 0):
            if end.any():
                closest[rows[end][from_goal[rows[end]].argmin()]] = True
    role, keepers, strays = role.copy(), [], []
    for t, rows in rows_by(people.track).items():
        rows = rows[np.isfinite(from_goal[rows])]
        if not len(rows):
            continue
        away = np.median(from_goal[rows])
        if role[t] == GOALKEEPER and away > NO_KEEPER:
            role[t] = REFEREE if odd[t] else PLAYER
            continue
        near = away < KEEPER_ZONE
        share = closest[rows].mean() if near else 0
        lasting = len(rows) >= ALIKE_S * rate
        # the detector knows referees well, so it takes more to overrule that
        sure = share >= CLOSEST and (lasting or role[t] != REFEREE) if odd[t] else share >= CLOSEST_ALIKE and lasting
        if sure or (near and odd[t] and role[t] == PLAYER):
            alone = share > EVER_CLOSEST or away < AT_GOAL
            keepers.append((odd[t] and alone, closest[rows].sum(), t, rows))
        elif odd[t] and role[t] == PLAYER:
            role[t] = REFEREE
            if away <= NO_KEEPER:
                strays.append((t, rows))
    # one goalkeeper at each end: first by a shirt of their own, then by who is closest to the goal
    # most of the time. A referee has such a shirt too, but is never the closest nor right by the goal
    taken, shirts = {-1: set(), 1: set()}, {-1: [], 1: []}
    for _, _, t, rows in sorted(keepers, key=lambda k: k[:2], reverse=True):
        frames = set(people.frame[rows].tolist())
        end = 1 if np.median(place[rows, 0]) > 0 else -1
        if len(frames & taken[end]) <= MIN_TRACK_S * rate:
            role[t] = GOALKEEPER
            taken[end] |= frames
            shirts[end] += [np.nanmedian(people.shirt[rows], axis=0)] if odd[t] else []
        elif odd[t]:
            role[t] = REFEREE
    # far from the goal, a goalkeeper is known by the shirt that was seen in it
    for t, rows in strays:
        frames, shirt = set(people.frame[rows].tolist()), np.nanmedian(people.shirt[rows], axis=0)
        end = 1 if np.median(place[rows, 0]) > 0 else -1
        same = any(np.linalg.norm(shirt - other) < SAME_SHIRT for other in shirts[end])
        if same and len(frames & taken[end]) <= 2 * MIN_TRACK_S * rate:
            role[t] = GOALKEEPER
            taken[end] |= frames
    return role


def _join(people, place, role, team, read, clip, cuts):
    """Join pieces of one person, drop what is not a player or referee, and number the rest from 1."""
    if not len(people):
        return people, place, np.zeros(1, int), np.full(1, -1), np.zeros(1, int)
    group = np.where(role == PLAYER, team, 1 + role)
    shirt = np.zeros(len(role), int)
    for t, rows in rows_by(people.track).items():
        shirt[t] = sure_number(read[rows]) if role[t] != REFEREE else 0
    track = rejoin(people, place, group, clip.fps, cuts, shirt)
    number = np.full(len(people), -1)
    roles, teams, shirts = [PLAYER], [-1], [0]  # number 0 is not used
    for rows in rows_by(track).values():
        if len(rows) < MIN_TRACK_S * clip.rate:
            continue
        known = place[rows][~np.isnan(place[rows, 0])]
        if len(known) and (np.abs(np.median(known, axis=0)) > [LENGTH / 2 + OUTSIDE, WIDTH / 2 + OUTSIDE]).any():
            continue
        old = people.track[rows[0]]
        number[rows] = len(roles)
        roles.append(int(role[old]))
        teams.append(int(team[old]) if role[old] == PLAYER else -1)
        shirts.append(sure_number(read[rows]) if role[old] != REFEREE else 0)
    keep = number >= 0
    kept = People(people.frame[keep], number[keep], *(getattr(people, f)[keep] for f in ("box", "score", "role", "shirt")))
    return kept, place[keep], np.array(roles), np.array(teams), np.array(shirts)


def _sides(people, place, role, team) -> tuple[np.ndarray, np.ndarray]:
    """Frames, and how much each says that team 0 defends the left goal, 0 to 1."""
    known = ~np.isnan(place[:, 0])
    who = np.where(role[people.track] == PLAYER, team[people.track], -1)
    frames, left = [], []
    for n, rows in rows_by(people.frame).items():
        rows = rows[known[rows]]
        a, b = (np.sort(place[rows[who[rows] == t], 0]) for t in (0, 1))
        k = min(3, len(a), len(b))
        if k < 2:
            continue
        # defenders stand deeper: compare the last three near the goal in view, and the whole teams
        end = slice(0, k) if np.concatenate([a, b]).mean() < 0 else slice(-k, None)
        frames.append(n)
        left.append(np.mean([a[end].mean() < b[end].mean(), a.mean() < b.mean()]))
    return np.array(frames, int), np.array(left, float)


class Ends:
    """Which team defends which goal."""

    def __init__(self, people: People, place, role, team, colours, cuts: list[int], fps: float):
        self.frames, self.left = _sides(people, place, role, team)
        self.cuts, self.fps, self.keepers = cuts, fps, {}
        if len(people):
            # one camera without a cut can run on through half-time
            edges = [people.frame.min(), *cuts, people.frame.max() + 1]
            parts = [np.linspace(a, b, max(1, math.ceil((b - a) / (SIDE_WINDOW_S * fps))) + 1)[1:-1] for a, b in pairwise(edges)]
            self.cuts = sorted([*cuts, *np.concatenate(parts).tolist()])
        self.keepers = self._by_keeper(people, place, role, colours)

    def defender(self, n: int, x: float) -> int:
        """The team that defends the goal on the side of `x` at frame `n`, or -1.

        Both the camera shot and the minutes around it are asked. The first is wrong when the teams are mixed up, as at
        a penalty, the other in a video of highlights, where it can be from the other half. Unless they agree,
        the goalkeeper's shirt decides.
        """
        shot = bisect.bisect_right(self.cuts, n)
        away = SIDE_WINDOW_S * self.fps
        here, around = self._vote(*self._bounds(shot)), self._vote(n - away, n + away)
        left = max(here, around) if here == around or -1 in (here, around) else -1
        if here != around or here < 0:
            left = self.keepers.get(shot, left)
        return left if x < 0 or left < 0 else 1 - left

    def _bounds(self, shot: int) -> tuple[float, float]:
        bounds = [-np.inf, *self.cuts, np.inf]
        return bounds[shot], bounds[shot + 1]

    def _vote(self, first: float, stop: float) -> int:
        """The team that defends the left goal, by how the players stand."""
        votes = self.left[(self.frames >= first) & (self.frames < stop)]
        if not len(votes) or abs(votes.mean() - 0.5) <= 0.1:
            return -1
        return int(votes.mean() < 0.5)

    def _by_keeper(self, people, place, role, colours) -> dict[int, int]:
        """The same for each camera shot with a goalkeeper in it, whose shirt stays the same all match."""
        from sklearn.cluster import KMeans

        if colours is None:
            return {}
        seen = []
        for t, rows in rows_by(people.track).items():
            if role[t] != GOALKEEPER:
                continue
            shirt = people.shirt[rows]
            shirt = np.nanmedian(shirt, axis=0) if np.isfinite(shirt).any() else np.full(3, np.nan)
            # one like a team's says nothing, and may be a player who was close to the goal
            if np.linalg.norm(shirt - colours, axis=1).min() > SAME_KEEPER:
                shots = np.searchsorted(self.cuts, people.frame[rows], side="right")
                for shot in np.unique(shots):
                    x = place[rows[shots == shot], 0]
                    if np.isnan(x).all():
                        continue
                    at_left = np.nanmedian(x) < 0
                    vote = self._vote(*self._bounds(shot))
                    seen.append((shot, at_left, vote if vote < 0 or at_left else 1 - vote, len(x), *shirt))
        seen = np.array(seen, float).reshape(-1, 7)
        if len(np.unique(seen[:, 4:], axis=0)) < 2:
            return {}
        shot, at_left, vote, count, shirt = seen[:, 0].astype(int), seen[:, 1] > 0, seen[:, 2], seen[:, 3], seen[:, 4:]
        # one shirt is brighter under a lamp or in the sun, but keeps its colour
        shirt = shirt * [LIGHT_COUNTS, 1, 1]
        found = KMeans(2, n_init=5, random_state=0).fit(shirt, sample_weight=count)
        off = np.linalg.norm(shirt - found.cluster_centers_[found.labels_], axis=1)
        if np.linalg.norm(np.subtract(*found.cluster_centers_) / [LIGHT_COUNTS, 1, 1]) < KEEPERS_APART:
            return {}
        sure = off < SAME_KEEPER
        told, agrees = sure & (vote >= 0), found.labels_ == vote
        answers = {}
        for n in np.unique(shot[sure]):
            # which shirt goes with which team is asked of the other shots: this one may be the one read wrong
            others = [told & (shot != n) & (found.labels_ == k) for k in (0, 1)]
            if not all(rows.any() for rows in others):
                continue
            right = np.array([np.average(agrees[rows], weights=count[rows]) for rows in others])
            if not ((right >= KEEPERS_SURE).all() or (right <= 1 - KEEPERS_SURE).all()):
                continue
            here = sure & (shot == n)
            owner = found.labels_[here] if right[0] > 0.5 else 1 - found.labels_[here]
            votes = np.bincount(np.where(at_left[here], owner, 1 - owner), count[here], minlength=2)
            if votes[0] != votes[1]:
                answers[int(n)] = int(votes.argmax())
        return answers


def _keeper_teams(people, place, role, team, ends):
    """A goalkeeper wears another colour, so ask which team defends that goal."""
    known = ~np.isnan(place[:, 0])
    team = team.copy()
    for t, rows in rows_by(people.track).items():
        x = place[rows, 0][known[rows]]
        if role[t] != GOALKEEPER or not len(x):
            continue
        defends = ends.defender(people.frame[rows[len(rows) // 2]], np.median(x))
        if defends >= 0:
            team[t] = defends
    return team


def _near_ball(match: Match) -> dict[int, tuple[int, int]]:
    """(player, team) at the ball for each frame. Player is -1 when two are equally near."""
    people, near = match.people, {}
    rows_at = rows_by(people.frame)
    playing = match.role[people.track] != REFEREE
    feet = people.feet
    for n, xy in zip(match.ball.frame.tolist(), match.ball.xy):
        rows = rows_at.get(n, np.zeros(0, int))
        rows = rows[playing[rows]]
        if not len(rows):
            continue
        height = people.box[rows, 3] - people.box[rows, 1]
        distance = np.linalg.norm(feet[rows] - xy, axis=1) / height
        order = distance.argsort()
        if distance[order[0]] > NEAR:
            continue
        first = people.track[rows[order[0]]]
        rivals = people.track[rows[order[distance[order] <= CLEAR * distance[order[0]]]]]
        teams = set(match.team[rivals].tolist())
        near[n] = (int(first) if len(rivals) == 1 else -1, teams.pop() if len(teams) == 1 else -1)
    return near


def _events(match: Match, hits: "list[Hit]", ends: Ends) -> list[Event]:
    clip, events = match.clip, []
    crowd = np.bincount(match.people.frame, minlength=clip.stop) if len(match.people) else np.zeros(clip.stop, int)
    ball_at = dict(zip(match.ball.frame.tolist(), match.ball_place))
    rows_at = rows_by(match.people.frame)
    taken = []
    for hit in sorted(hits, key=lambda h: -h.score):
        if hit.label not in SHOWN or hit.score < MIN_SCORE:
            continue
        n = clip.start + round((hit.time * clip.fps - clip.start) / clip.step) * clip.step
        half = round(clip.rate / 2) * clip.step
        around = [crowd[m] for m in range(n - half, n + half + 1, clip.step) if clip.start <= m < clip.stop]
        if not around or np.median(around) < WIDE_PEOPLE:
            continue
        if any(abs(n - c) < clip.fps for c in match.cuts) or any(abs(hit.time - t) < SAME_MOMENT_S for t in taken):
            continue
        taken.append(hit.time)
        find = _header if hit.label == "header" else _passer if hit.label in PASSES else _kicker
        player, team = find(match, n, rows_at)
        defends_right = ends.defender(n, 1)
        goal = 0 if -1 in (team, defends_right) else -1 if team == defends_right else 1
        if hit.label == "shot" and (in_view := _goal_in_view(match, rows_at.get(n, []))):
            # a shot is by the team that attacks that goal, whoever was nearest to the ball
            goal = in_view
            if defends_right >= 0 and team != (attacks := defends_right if goal < 0 else 1 - defends_right):
                player, team = _last_at_ball(match, n, attacks), attacks
        # the ball of a header is metres up, and would be placed far behind the player
        x, y = _where(match, rows_at.get(n, []), player, None if hit.label == "header" else ball_at.get(n))
        events.append(Event(hit.time, hit.label, hit.score, team, player, float(x), float(y), goal * LENGTH / 2 or np.nan))
    return sorted(events, key=lambda e: e.time)


def _kicker(match: Match, n: int, rows_at: dict) -> tuple[int, int]:
    """(player, team) of the last one at the ball in the half second up to frame `n`."""
    back = (match.holder.get(m) for m in range(n, n - round(match.clip.fps * 0.5), -match.clip.step))
    return next((who for who in back if who), (-1, -1))


def _passer(match: Match, n: int, rows_at: dict) -> tuple[int, int]:
    """(player, team) of who passed at frame `n`. The one nearest to the ball just then is often an opponent it flies
    past, so the team is the one that had the ball before and after, and the player the last of that team at it."""
    clip = match.clip
    shot = bisect.bisect_right(match.cuts, n)
    lead = 0.0
    for start, stop in PARTS:
        first, last = (n + round(s * clip.rate) * clip.step for s in (start, stop))
        teams = [match.holder[m][1] for m in range(first, last, clip.step) if m in match.holder and bisect.bisect_right(match.cuts, m) == shot]
        a, b = teams.count(0), teams.count(1)
        lead += (b - a) / (a + b + FEW_S * clip.rate)
    last = n - round(KICK_S * clip.rate) * clip.step
    back = [match.holder[m] for m in range(last, last - round(clip.fps * HELD_S), -clip.step) if m in match.holder]
    # someone whose team is not known, mostly a goalkeeper, counts alone
    unknown = [player for player, team in back if team < 0 <= player]
    keeper = max(unknown, key=unknown.count, default=-1)
    if unknown.count(keeper) > sum(team >= 0 for _, team in back):
        return keeper, -1
    if abs(lead) <= CLOSE_CALL:
        return -1, -1
    team = int(lead > 0)
    return next((p for p, t in back if t == team and p >= 0), -1), team


def _header(match: Match, n: int, rows_at: dict) -> tuple[int, int]:
    """(player, team) of the head nearest to the ball around frame `n`. -1 when nobody is near, or two are."""
    clip, people, near = match.clip, match.people, {}
    half = round(HEADER_S * clip.fps)
    for i in np.flatnonzero(np.abs(match.ball.frame - n) <= half):
        rows = rows_at.get(int(match.ball.frame[i]), np.zeros(0, int))
        for r in rows[match.role[people.track[rows]] != REFEREE]:
            x1, y1, x2, y2 = people.box[r]
            head = (x1 + x2) / 2, y1 + HEAD * (y2 - y1)
            away = np.hypot(*(match.ball.xy[i] - head)) / (y2 - y1)
            near[people.track[r]] = min(away, near.get(people.track[r], np.inf))
    if not near or min(near.values()) > HEADED:
        return -1, -1
    first = min(near, key=near.get)
    rivals = [t for t, away in near.items() if away <= CLEAR * near[first]]
    teams = {int(match.team[t]) for t in rivals}
    return int(first) if len(rivals) == 1 else -1, teams.pop() if len(teams) == 1 else -1


def _last_at_ball(match: Match, n: int, team: int) -> int:
    """The last player of this team at the ball in the second up to frame `n`, or -1."""
    back = (match.holder.get(m, (-1, -1)) for m in range(n, n - round(match.clip.fps), -match.clip.step))
    return next((player for player, side in back if side == team and player >= 0), -1)


def _goal_in_view(match: Match, rows) -> int:
    """-1 when the people in view are at the left goal, 1 at the right one, 0 in between."""
    x = match.place[rows, 0]
    if np.isnan(x).all() or abs(np.nanmean(x)) < ONE_HALF:
        return 0
    return int(np.sign(np.nanmean(x)))


def _where(match: Match, rows, player: int, ball: np.ndarray | None) -> np.ndarray:
    """The player's feet when known: they are on the ground, the ball may not be."""
    for r in rows:
        if match.people.track[r] == player and not np.isnan(match.place[r, 0]):
            return match.place[r]
    return np.full(2, np.nan) if ball is None else ball


def frames_at_ball(match: Match) -> list[int]:
    """In how many frames team 0 and team 1 were the ones at the ball."""
    teams = [team for _, team in match.holder.values()]
    return [teams.count(0), teams.count(1)]
