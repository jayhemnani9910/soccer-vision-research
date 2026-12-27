"""Put the separate results together: who is who, where the ball is, and who did what."""

from dataclasses import dataclass

import numpy as np

from .ball import BallPath, ball_path, without_lamps
from .pitch import LENGTH, WIDTH, Fit, fill_between, to_pitch
from .rejoin import rejoin
from .spot import Hit
from .teams import GOALKEEPER, PLAYER, REFEREE, odd_shirts, settle_roles, shown_colours, split_by_shirt, team_colours
from .track import People, rows_by
from .video import Clip

OUTSIDE = 4.0  # metres beyond the lines; people who stay further out are staff or crowd
MIN_TRACK_S = 0.4  # shorter tracks are mostly false boxes
NEAR = 0.6  # the ball is at someone's feet within this many of their own heights
CLEAR = 1.5  # the second nearest person must be this many times further away
KEEPER_ZONE = 18.0  # metres from the goal line
GOAL_MOUTH = (11.0, 12.0)  # metres from the goal line and from its middle: no referee spends their time here
SIDE_WINDOW_S = 120  # teams change ends at half-time, so only look this far around
WIDE_PEOPLE = 6  # with fewer people in view it is a close-up, where events cannot be told
SAME_MOMENT_S = 0.2  # two labels this close together are two names for one event

MIN_SCORE = 0.3  # the default of the network's author
# The network also knows out, block, tackle and goal, but scores badly on them in its author's own test
SHOWN = {"pass", "drive", "high pass", "header", "cross", "throw-in", "shot", "free kick"}


@dataclass
class Event:
    time: float
    label: str
    score: float
    team: int  # -1 when not known
    player: int  # -1 when not known
    x: float  # metres, where the ball was; nan when not known
    y: float


@dataclass
class Match:
    clip: Clip
    cuts: list[int]
    people: People  # `track` is the player number
    place: np.ndarray  # metres on the pitch per row of people, nan when not known
    role: np.ndarray  # per player number
    team: np.ndarray  # per player number: 0, 1, or -1
    colours: np.ndarray | None  # Lab shirt colour of team 0 and 1, for showing
    on_pitch: list[int]  # frames where the camera could be placed
    ball: BallPath
    ball_place: np.ndarray
    holder: dict[int, int]  # frame number -> player number at the ball
    events: list[Event]


def assemble(
    clip: Clip,
    people: People,
    cuts: list[int],
    candidates: dict[int, np.ndarray],
    fits: dict[int, Fit],
    hits: list[Hit],
) -> Match:
    cameras = fill_between(fits, clip, cuts)
    ball = ball_path(without_lamps(candidates, people), clip.width, clip.fps, clip.step, cuts)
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
        odd = odd_shirts(people, colours)
        role, team = _odd_roles(people, place, role, odd), np.where(odd, -1, team)
    people, place, role, team = _join(people, place, role, team, clip, cuts)
    if colours is not None:
        colours = shown_colours(people, team, colours)
    team = _keeper_teams(people, place, role, team, clip.fps)
    match = Match(clip, cuts, people, place, role, team, colours, sorted(cameras), ball, locate(ball.frame, ball.xy, cameras), {}, [])
    near = _near_ball(match)
    match.holder = {n: who for n, (who, _) in near.items() if who >= 0}
    match.events = _events(match, hits, near)
    return match


def locate(frame: np.ndarray, pixels: np.ndarray, cameras: dict[int, np.ndarray]) -> np.ndarray:
    place = np.full((len(frame), 2), np.nan)
    for n, rows in rows_by(frame).items():
        if n in cameras:
            place[rows] = to_pitch(cameras[n], pixels[rows])
    return place


def _odd_roles(people, place, role, odd):
    """Someone in neither team's shirt is a goalkeeper when they stay near a goal, and the referee elsewhere."""
    role = role.copy()
    for t, rows in rows_by(people.track).items():
        known = place[rows][~np.isnan(place[rows, 0])]
        if not odd[t] or not len(known):
            continue
        x, y = np.median(np.abs(known), axis=0)
        depth = LENGTH / 2 - x
        if depth < GOAL_MOUTH[0] and y < GOAL_MOUTH[1]:
            role[t] = GOALKEEPER
        elif role[t] == PLAYER:
            role[t] = GOALKEEPER if depth < KEEPER_ZONE else REFEREE
    return role


def _join(people, place, role, team, clip, cuts):
    """Join pieces of one person, drop what is not a player or referee, and number the rest from 1."""
    if not len(people):
        return people, place, np.zeros(1, int), np.full(1, -1)
    group = np.where(role == PLAYER, team, 1 + role)
    track = rejoin(people, place, group, clip.fps, cuts)
    number = np.full(len(people), -1)
    roles, teams = [PLAYER], [-1]  # number 0 is not used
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
    keep = number >= 0
    kept = People(people.frame[keep], number[keep], *(getattr(people, f)[keep] for f in ("box", "score", "role", "shirt")))
    return kept, place[keep], np.array(roles), np.array(teams)


def _keeper_teams(people, place, role, team, fps):
    """A goalkeeper wears another colour, so ask which team defends that goal."""
    known = ~np.isnan(place[:, 0])
    who = np.where(role[people.track] == PLAYER, team[people.track], -1)
    frames, left = [], []  # left: does team 0 defend the left goal in this frame?
    for n, rows in rows_by(people.frame).items():
        rows = rows[known[rows]]
        a, b = (np.sort(place[rows[who[rows] == t], 0]) for t in (0, 1))
        k = min(3, len(a), len(b))
        if k < 2:
            continue
        # the deepest players near the goal in view are mostly its defenders
        end = slice(0, k) if np.concatenate([a, b]).mean() < 0 else slice(-k, None)
        frames.append(n)
        left.append(a[end].mean() < b[end].mean())
    frames, left = np.array(frames), np.array(left, float)
    team = team.copy()
    for t, rows in rows_by(people.track).items():
        x = place[rows, 0][known[rows]]
        if role[t] != GOALKEEPER or not len(x):
            continue
        first, last = people.frame[rows[0]] - SIDE_WINDOW_S * fps, people.frame[rows[-1]] + SIDE_WINDOW_S * fps
        votes = left[(frames >= first) & (frames <= last)] if len(frames) else left
        if len(votes) and abs(votes.mean() - 0.5) > 0.1:
            team[t] = int((votes.mean() > 0.5) != (np.median(x) < 0))
    return team


def _near_ball(match: Match) -> dict[int, tuple[int, int]]:
    """(player, team) at the ball for each frame. Player is -1 when two are equally near."""
    people, near = match.people, {}
    rows_at = rows_by(people.frame)
    playing = match.role[people.track] != REFEREE
    for n, xy in zip(match.ball.frame.tolist(), match.ball.xy):
        rows = rows_at.get(n, np.zeros(0, int))
        rows = rows[playing[rows]]
        if not len(rows):
            continue
        height = people.box[rows, 3] - people.box[rows, 1]
        distance = np.linalg.norm(people.feet[rows] - xy, axis=1) / height
        order = distance.argsort()
        if distance[order[0]] > NEAR:
            continue
        first = people.track[rows[order[0]]]
        rivals = people.track[rows[order[distance[order] <= CLEAR * distance[order[0]]]]]
        teams = set(match.team[rivals].tolist())
        near[n] = (int(first) if len(rivals) == 1 else -1, teams.pop() if len(teams) == 1 else -1)
    return near


def _events(match: Match, hits: list[Hit], near: dict[int, tuple[int, int]]) -> list[Event]:
    clip, events = match.clip, []
    crowd = np.bincount(match.people.frame, minlength=clip.stop) if len(match.people) else np.zeros(clip.stop, int)
    ball_at = dict(zip(match.ball.frame.tolist(), match.ball_place))
    taken = []
    for hit in sorted(hits, key=lambda h: -h.score):
        if hit.label not in SHOWN or hit.score < MIN_SCORE:
            continue
        n = clip.start + round((hit.time * clip.fps - clip.start) / clip.step) * clip.step
        around = crowd[max(0, n - round(clip.fps / 2)) : n + round(clip.fps / 2) + 1]
        if not len(around) or np.median(around[around > 0] if around.any() else around) < WIDE_PEOPLE:
            continue
        if any(abs(n - c) < clip.fps for c in match.cuts) or any(abs(hit.time - t) < SAME_MOMENT_S for t in taken):
            continue
        taken.append(hit.time)
        # the last person at the ball up to that moment, looking back at most half a second
        window = range(n + 2 * clip.step, n - round(clip.fps / 2), -clip.step)
        player, team = next((near[m] for m in window if m in near), (-1, -1))
        x, y = ball_at.get(n, (np.nan, np.nan))
        events.append(Event(hit.time, hit.label, hit.score, team, player, float(x), float(y)))
    return sorted(events, key=lambda e: e.time)


def possession(match: Match) -> list[float] | None:
    """Share of the time at the ball for team 0 and 1."""
    teams = [match.team[p] for p in match.holder.values()]
    counts = [teams.count(0), teams.count(1)]
    return [c / sum(counts) for c in counts] if sum(counts) else None
