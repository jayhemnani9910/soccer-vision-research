from dataclasses import replace

import numpy as np
import pytest
from conftest import BLACK, FRAMES, MATRIX, RED, WHITE, YELLOW, people, person

from soccer_vision.ground import Fit, fill_between, steady, to_pitch
from soccer_vision.match import Ends, _kicker, _passer, _smooth, assemble, crowded_share, frames_at_ball
from soccer_vision.rejoin import rejoin
from soccer_vision.spot import Hit, peaks
from soccer_vision.teams import GOALKEEPER, PLAYER, REFEREE, judge_shirts, split_by_shirt, team_colours
from soccer_vision.track import People
from soccer_vision.video import Clip


def number_at(match, x, y):
    """The player number of whoever stands at (x, y) metres."""
    return int(match.people.track[np.nanargmin(np.linalg.norm(match.place - [x, y], axis=1))])


def ball_at(x, y, frames=range(FRAMES)):
    return {n: np.array([[16 * x + 960, 16 * y + 540, 0.8]]) for n in frames}


def test_everyone_gets_the_right_role_and_team(clip, fits, squad):
    match = assemble(clip, squad, [], {}, fits, [])
    assert len(match.role) - 1 == 14
    keeper, referee = number_at(match, -50, 0), number_at(match, 0, 0)
    assert match.role[keeper] == GOALKEEPER
    assert match.role[referee] == REFEREE
    assert match.team[referee] == -1
    red, white = number_at(match, -40, -15), number_at(match, -25, -12)
    assert match.team[[red, white, keeper]].tolist() == [0, 1, 0]


def test_keeper_in_a_shirt_like_the_other_team(clip, fits):
    """Seen in real clips: a grey keeper behind the red team, playing against white."""
    grey = [190.0, 128, 130]
    rows = people(
        *(person(i, -40 + 3 * i, 5 * i - 15, RED) for i in range(6)),
        *(person(10 + i, -25 + 3 * i, 5 * i - 12, WHITE) for i in range(6)),
        person(20, -50, 0, grey),
    )
    match = assemble(clip, rows, [], {}, fits, [])
    keeper = number_at(match, -50, 0)
    assert (match.role[keeper], match.team[keeper]) == (GOALKEEPER, 0)


def test_referee_near_the_goal_is_not_a_second_keeper(clip, fits, squad):
    corner = people(person(40, -43, 6, [20.0, 128, 128], role=REFEREE))
    both = squad.__class__(*(np.concatenate([getattr(squad, f), getattr(corner, f)]) for f in squad.__dataclass_fields__))
    match = assemble(clip, both, [], {}, fits, [])
    assert match.role[number_at(match, -43, 6)] == REFEREE
    assert match.role[number_at(match, -50, 0)] == GOALKEEPER


def test_event_goes_to_the_player_at_the_ball(clip, fits, squad):
    hits = [Hit(2.0, "pass", 0.9), Hit(2.1, "drive", 0.5), Hit(4.0, "pass", 0.2), Hit(5.0, "goal", 0.9)]
    match = assemble(clip, squad, [], ball_at(-40, -15), fits, hits)
    # one moment is one event, weak ones are left out, and goals are not trusted
    assert [(e.label, e.time) for e in match.events] == [("pass", 2.0)]
    event = match.events[0]
    assert event.player == number_at(match, -40, -15)
    assert event.team == 0
    assert (event.x, event.y) == pytest.approx((-40, -15))
    assert frames_at_ball(match) == [FRAMES, 0]


def test_event_between_two_opponents_names_nobody(clip, fits, squad):
    rows = people(
        *(person(i, 3 * i, 20, RED) for i in range(4)),
        *(person(10 + i, 3 * i, -20, WHITE) for i in range(4)),
        person(5, -10, 0, RED),
        person(15, -9, 0, WHITE),
    )
    event = assemble(clip, rows, [], ball_at(-9.5, 0), fits, [Hit(2.0, "pass", 0.9)]).events[0]
    assert (event.player, event.team) == (-1, -1)


def test_no_events_next_to_a_cut_or_in_a_close_up(clip, fits, squad):
    hits = [Hit(2.0, "pass", 0.9)]
    assert not assemble(clip, squad, [60], ball_at(-40, -15), fits, hits).events
    few = people(person(0, 0, 0, RED), person(1, 5, 0, WHITE))
    assert not assemble(clip, few, [], ball_at(0, 0), fits, hits).events


def test_nothing_found_at_all(clip):
    empty = people(person(0, 0, 0, RED)).__class__(*(np.zeros((0, *s)) for s in ((), (), (4,), (), (), (3,))))
    match = assemble(clip, empty, [], {}, {}, [Hit(2.0, "pass", 0.9)])
    assert len(match.people) == 0
    assert match.events == []
    assert frames_at_ball(match) == [0, 0]


def test_without_the_pitch_there_are_still_teams(clip, squad):
    match = assemble(clip, squad, [], ball_at(-40, -15), {}, [Hit(2.0, "pass", 0.9)])
    assert np.isnan(match.place).all()
    assert match.events[0].team == 0
    assert np.isnan(match.events[0].x)
    # the keeper and the referee cannot be told apart, but they are in neither team
    assert np.bincount(match.team[1:] + 1).tolist() == [2, 6, 6]


def test_event_is_not_given_to_the_receiver(clip, fits, squad):
    ball = {**ball_at(-40, -15, range(51)), **ball_at(-25, -12, range(51, FRAMES))}
    match = assemble(clip, squad, [], ball, fits, [Hit(2.0, "pass", 0.9)])
    assert match.events[0].player == number_at(match, -40, -15)


def test_pass_timed_a_moment_late_is_not_given_to_the_receiver(clip, fits, squad):
    ball = {**ball_at(-40, -15, range(45)), **ball_at(-37, -10, range(50, FRAMES))}
    for n in range(45, 50):  # to a team-mate, who has it from frame 48
        ball |= ball_at(-40 + 0.5 * (n - 44), -15 + 5 / 6 * (n - 44), [n])
    match = assemble(clip, squad, [], ball, fits, [Hit(1.92, "pass", 0.9)])
    assert match.events[0].player == number_at(match, -40, -15)


def test_ball_between_two_team_mates_still_counts_for_the_team(clip, fits, squad):
    mate = people(person(7, -39, -15, RED))
    rows = squad.__class__(*(np.concatenate([getattr(squad, f), getattr(mate, f)]) for f in squad.__dataclass_fields__))
    match = assemble(clip, rows, [], ball_at(-39.5, -15), fits, [])
    assert frames_at_ball(match) == [FRAMES, 0]
    assert {player for player, _ in match.holder.values()} == {-1}


def test_one_player_is_never_in_two_places(clip):
    """A track that loses the pitch keeps going, so a new track beside it is someone else."""
    rows = people(person(0, 0, 0, RED, frames=range(60)), person(1, 1, 0, RED, frames=range(50, 100)))
    place = np.where((rows.track == 0) & (rows.frame > 40), np.nan, rows.track.astype(float))
    joined = rejoin(rows, np.column_stack([place, place]), np.array([0, 0]), 25, [])
    assert len(set(joined.tolist())) == 2


def test_goalkeeper_far_from_the_goal_is_known_by_the_shirt(clip, fits, squad):
    early = squad.__class__(*(getattr(squad, f)[(squad.track != 20) | (squad.frame < 100)] for f in squad.__dataclass_fields__))
    far = people(person(41, -28, 14, YELLOW, frames=range(120, 200)), person(42, -28, -20, BLACK, frames=range(120, 200)))
    rows = squad.__class__(*(np.concatenate([getattr(early, f), getattr(far, f)]) for f in squad.__dataclass_fields__))
    match = assemble(clip, rows, [], {}, fits, [])
    keeper = match.people.track[(match.people.frame == 150) & (np.abs(match.place - [-28, 14]).max(1) < 0.5)]
    other = match.people.track[(match.people.frame == 150) & (np.abs(match.place - [-28, -20]).max(1) < 0.5)]
    assert (match.role[keeper].tolist(), match.team[keeper].tolist()) == ([GOALKEEPER], [0])
    assert match.role[other].tolist() == [REFEREE]


def test_no_shirt_seen_means_no_team(clip, fits, squad):
    hidden = people(person(8, 20, 20, [np.nan] * 3))
    rows = squad.__class__(*(np.concatenate([getattr(squad, f), getattr(hidden, f)]) for f in squad.__dataclass_fields__))
    match = assemble(clip, rows, [], {}, fits, [])
    assert match.team[number_at(match, 20, 20)] == -1


def test_referee_passing_the_goal_stays_referee(clip, fits, squad):
    keep = squad.track != 20
    rows = squad.__class__(*(getattr(squad, f)[keep] for f in squad.__dataclass_fields__))
    passing = people(person(40, -50, 1, [20.0, 128, 128], role=REFEREE, frames=range(12)))
    rows = squad.__class__(*(np.concatenate([getattr(rows, f), getattr(passing, f)]) for f in squad.__dataclass_fields__))
    match = assemble(clip, rows, [], {}, fits, [])
    assert match.role[number_at(match, -50, 1)] == REFEREE


def test_yellow_players_called_referee_by_the_detector(clip, fits):
    red = [person(i, -40 + 3 * i, 5 * i - 15, RED) for i in range(6)]
    yellow = [person(10 + i, -25 + 3 * i, 5 * i - 12, YELLOW, role=REFEREE if i < 3 else 0) for i in range(6)]
    match = assemble(clip, people(*red, *yellow, person(30, 0, 25, BLACK, role=REFEREE)), [], {}, fits, [])
    assert match.role[number_at(match, -25, -12)] == 0
    assert match.team[number_at(match, -25, -12)] == 1
    assert match.role[number_at(match, 0, 25)] == REFEREE


def test_camera_that_jumps_is_a_wrong_fit(clip, fits, squad):
    flipped = Fit(MATRIX @ np.diag([-1.0, -1, 1]), np.array([0, -140, -15]), 0.3)
    match = assemble(clip, squad, [], {}, {**fits, 100: flipped}, [])
    assert number_at(match, -40, -15) == number_at(assemble(clip, squad, [], {}, fits, []), -40, -15)
    placed = match.place[~np.isnan(match.place[:, 0])]
    assert (np.abs(placed[:, 1]) < 16).all()
    # another shot may come from another camera
    assert steady({0: fits[0], 10: fits[0], 20: fits[0], 100: flipped}, [90]).keys() == {0, 10, 20, 100}
    # with two there is no telling which is wrong; halfway between them there would be no camera at all
    assert steady({0: fits[0], 20: flipped, 40: fits[0], 50: fits[0]}, [25]).keys() == {40, 50}
    aside = Fit(MATRIX, fits[0].camera + [40, 0, 0], 1.0)
    assert not steady({0: fits[0], 20: aside}, []) and len(steady({0: fits[0], 20: fits[0]}, [])) == 2
    assemble(clip, squad, [25], {}, {0: fits[0], 20: flipped, 40: fits[0], 60: fits[0]}, [])


def test_only_one_goalkeeper_at_each_end(clip, fits, squad):
    near = person(31, -43.5, 1, BLACK)
    rows = squad.__class__(*(np.concatenate([getattr(squad, f), getattr(people(near), f)]) for f in squad.__dataclass_fields__))
    match = assemble(clip, rows, [], {}, fits, [])
    assert match.role[number_at(match, -50, 0)] == GOALKEEPER
    assert match.role[number_at(match, -43.5, 1)] == REFEREE
    assert match.team[number_at(match, -43.5, 1)] == -1


def test_ball_in_the_air_has_no_place_on_the_pitch(clip, fits, squad):
    match = assemble(clip, squad, [], ball_at(56, 33, range(100)) | ball_at(58, 33, range(100, 200)), fits, [Hit(2.0, "cross", 0.9)])
    known = ~np.isnan(match.ball_place[:, 0])
    assert known[:90].all() and not known[110:].any()


def test_event_happens_where_the_player_stands(clip, fits, squad):
    match = assemble(clip, squad, [], ball_at(-39.5, -16), fits, [Hit(2.0, "pass", 0.9)])
    assert (match.events[0].x, match.events[0].y) == pytest.approx((-40, -15))


def test_one_kind_of_shirt_is_not_two_teams(clip, fits):
    noise = np.random.default_rng(0)
    same = people(*(person(i, 4 * i - 16, i, RED) for i in range(8)))
    same.shirt = same.shirt + noise.normal(0, 3, same.shirt.shape)
    # everyone also differs a little from the others
    same.shirt += noise.normal(0, 3, (8, 3))[same.track]
    match = assemble(clip, same, [], {}, fits, [])
    assert match.colours is None
    assert len(set(match.people.track.tolist())) == 8


def test_track_that_jumps_to_an_opponent_is_split():
    rows = people(
        person(0, 0, 0, RED, frames=range(100)) + person(0, 1, 0, WHITE, frames=range(100, 200)),
        *(person(i, 5 * i, 5, RED) for i in range(1, 4)),
        *(person(i, 5 * i, -5, WHITE) for i in range(4, 7)),
    )
    fixed, team = split_by_shirt(rows, team_colours(rows, 25), 25)
    first, second = fixed.track[fixed.frame == 50][0], fixed.track[fixed.frame == 150][0]
    assert first != second
    assert (team[first], team[second]) == (0, 1)


def test_rejoin_needs_same_team_reach_and_no_cut():
    rows = people(person(0, 0, 0, RED, frames=range(50)), person(1, 4, 0, RED, frames=range(75, 125)))
    place = np.array([[0.0, 0] if t == 0 else [4.0, 0] for t in rows.track])

    def tracks(place=place, group=(0, 0), cuts=(), shirt=None):
        return len(set(rejoin(rows, place, np.array(group), 25, list(cuts), shirt).tolist()))

    assert tracks() == 1
    assert tracks(group=(0, 1)) == 2
    assert tracks(cuts=[60]) == 2
    assert [tracks(shirt=np.array(s)) for s in ([7, 0], [7, 7], [17, 7], [7, 8])] == [1, 1, 1, 2]
    assert tracks(place=place * 10) == 2  # 40 m in one second


def test_a_piece_without_a_number_does_not_join_two_numbers():
    rows = people(*(person(t, 0, 0, RED, frames=range(60 * t, 60 * t + 50)) for t in range(3)))
    for shirt, count in ([10, 0, 7], 2), ([17, 7, 27], 2), ([10, 0, 10], 1):
        joined = rejoin(rows, np.zeros((len(rows), 2)), np.zeros(3, int), 25, [], np.array(shirt))
        assert len(set(joined.tolist())) == count


def test_camera_is_carried_along_close_to_a_fit_in_the_same_shot(clip):
    """The camera swings one pixel a frame, then the other way: a straight line between the fits would be wrong."""
    clip = replace(clip, stop=400)
    shift = [min(n, 40 - n) if n <= 40 else 0 for n in clip.numbers]
    at = [np.array([[1, 0, s], [0, 1, 0], [0, 0, 1]]) for s in shift]
    moves = {n: at[n] @ np.linalg.inv(at[n - 1]) for n in clip.numbers[1:]}
    fits = {n: Fit(at[n] @ MATRIX, None, 1) for n in (0, 40, 399)}
    full = fill_between(fits, clip, [], moves)
    assert sorted(full) == [*range(91), *range(349, 400)]  # 2 seconds past the fits; the hole of 14.4 s stays
    assert to_pitch(full[20], np.array([[980.0, 540]])) == pytest.approx(np.array([[0.0, 0]]), abs=1e-6)
    # the fit at 40 says nothing about the shot before the cut
    cut = fill_between({40: fits[40]}, clip, [30], moves)
    assert sorted(cut) == [*range(30, 91)]


def test_peaks_fade_their_neighbours():
    scores = np.zeros(100)
    scores[[20, 22, 60]] = 0.9, 0.8, 0.5
    assert [i for i, _ in peaks(scores, 12, 0.3)] == [20, 60]


def test_a_blue_shirt_near_the_camera_is_no_referee():
    """Far away grass dulls the blue. Near the camera it is far bluer than the team's average, and still the same shirt."""
    colours = np.array([[116.0, 134, 97], [202, 127, 119]])
    near, other_hue, black = [105.0, 152, 69], [105.0, 190, 170], [10.0, 128, 126]
    shirts = people(person(0, 0, 0, colours[0]), person(1, 5, 0, near), person(2, 10, 0, other_hue), person(3, 15, 0, black))
    odd, _ = judge_shirts(shirts, colours)
    assert odd.tolist() == [False, False, True, True]


def test_a_referee_is_not_the_second_team():
    """Eight people in red and a referee the detector calls a player: that is one team, so no teams are named."""
    reds = [person(i, 3 * i - 20, 0, RED) for i in range(8)]
    assert team_colours(people(*reds, person(9, 20, 10, BLACK)), 25) is None
    assert team_colours(people(*reds, *(person(10 + i, 3 * i, 10, BLACK) for i in range(4))), 25) is not None


def test_too_many_people_in_a_team_are_noticed(clip, fits):
    reds = [person(i, 3 * i - 40, 0, RED, frames=range(FRAMES if i < 11 else FRAMES // 4)) for i in range(13)]
    whites = [person(20 + i, 3 * i - 30, 15, WHITE) for i in range(8)]
    match = assemble(clip, people(*reds, *whites), [], {}, fits, [])
    assert crowded_share(match) == pytest.approx(0.25, abs=0.02)


def held(*spells) -> dict[int, tuple[int, int]]:
    """Who is at the ball, from (first frame, stop, player, team)."""
    return {n: (player, team) for first, stop, player, team in spells for n in range(first, stop)}


def test_a_pass_belongs_to_the_team_that_had_the_ball(clip, squad, fits):
    """The ball flies past one man of the other side just as the pass is spotted."""
    match = assemble(clip, squad, [], {}, fits, [])
    match.holder = held((80, 97, 4, 0), (97, 100, 9, 1), (100, 103, -1, -1))
    assert _passer(match, 102, {}) == (4, 0)
    assert _kicker(match, 99, {}) == (9, 1)  # anything else is done by whoever is there
    match.holder = held((90, 100, -1, 1))
    assert _passer(match, 102, {}) == (-1, 1)  # two of one team equally near
    match.holder = {}
    assert _passer(match, 102, {}) == _kicker(match, 102, {}) == (-1, -1)


def test_a_ball_won_and_passed_on_at_once(clip, squad, fits):
    """Red had the ball for longer, but white took it, passed, and a white team-mate has it next."""
    match = assemble(clip, squad, [], {}, fits, [])
    match.holder = held((80, 93, 4, 0), (94, 100, 9, 1), (115, 140, 10, 1))
    assert _passer(match, 102, {}) == (9, 1)


def test_a_pass_long_after_the_ball_was_last_seen_at_50_fps(clip, squad, fits):
    """Only every second frame is read, and red had the ball from 1.7 to 1.2 seconds before.
    What white does with it 2.6 seconds later is another story."""
    match = assemble(clip, squad, [], {}, fits, [])
    match.clip = replace(clip, fps=50.0, step=2)
    match.holder = {**{n: (4, 0) for n in range(114, 140, 2)}, **{n: (9, 1) for n in range(330, 400, 2)}}
    assert _passer(match, 200, {}) == (-1, 0)


def test_too_little_to_name_a_team(clip, squad, fits):
    match = assemble(clip, squad, [], {}, fits, [])
    for spell in (100, 107, 9, 1), (120, 122, 9, 1):  # the ball flying past someone, two frames of someone later
        match.holder = held(spell)
        assert _passer(match, 100, {}) == (-1, -1)


def test_a_close_call_names_no_team(clip, squad, fits):
    match = assemble(clip, squad, [], {}, fits, [])
    match.holder = held((81, 93, 4, 0), (94, 100, 9, 1))
    assert _passer(match, 102, {}) == (-1, -1)


def test_what_is_seen_after_a_cut_says_nothing_about_the_pass(clip, squad, fits):
    match = assemble(clip, squad, [], {}, fits, [])
    match.holder = held((95, 100, 4, 0), (115, 160, 10, 1))
    assert _passer(match, 102, {}) == (-1, -1)  # red before it, white after it
    match.cuts = [112]
    assert _passer(match, 102, {}) == (4, 0)


def test_a_shot_is_by_the_team_that_attacks_that_goal(clip, fits, squad):
    """Seen in a real match: the defender beside the ball got the goal."""
    white = number_at(assemble(clip, squad, [], {}, fits, []), -25, -12)
    for place, player in ((-40, -15), -1), ((-25, -12), white):  # beside a red defender, beside a white attacker
        event = assemble(clip, squad, [], ball_at(*place), fits, [Hit(4.0, "shot", 0.9)]).events[0]
        assert (event.team, event.player) == (1, player)
    # without the pitch there is only who was nearest
    assert assemble(clip, squad, [], ball_at(-40, -15), {}, [Hit(4.0, "shot", 0.9)]).events[0].team == 0


def test_a_goalkeeper_of_unknown_team_can_pass(clip, squad):
    match = assemble(clip, squad, [], {}, {}, [])
    match.holder = held((80, 97, 13, -1), (97, 98, -1, -1), (98, 100, 4, 0))
    assert _passer(match, 101, {}) == (13, -1)
    match.holder = held((40, 79, 4, 0), (90, 94, 4, 0), (87, 89, 13, -1), (95, 98, 14, -1))
    assert _passer(match, 100, {}) == (4, 0)  # two of them do not add up


def test_in_highlights_the_other_half_does_not_decide_who_shot(clip):
    """Four seconds of the first half, in which white attacks the left goal, then the second half with the ends changed."""
    clip = replace(clip, stop=700)
    first, second = range(100), range(100, 700)
    rows = people(
        *(person(i, -46 + 2 * i, 5 * i - 15, RED, frames=first) for i in range(6)),
        *(person(10 + i, -38 + 2 * i, 5 * i - 12, WHITE, frames=first) for i in range(6)),
        *(person(20 + i, -46 + 2 * i, 5 * i - 15, WHITE, frames=second) for i in range(6)),
        *(person(30 + i, -38 + 2 * i, 5 * i - 12, RED, frames=second) for i in range(6)),
    )
    fits = {n: Fit(MATRIX, np.array([0, 60, -15.0]), 1.0) for n in range(0, 700, 20)}
    match = assemble(clip, rows, [100], ball_at(-38, -12, range(700)), fits, [Hit(2.0, "shot", 0.9), Hit(20.0, "shot", 0.9)])
    assert [match.colours[e.team, 0] > 150 for e in match.events] == [True, False]  # white, then red
    assert [e.goal_x for e in match.events] == [-52.5, -52.5]  # where they were shooting


def test_a_box_that_loses_its_feet_does_not_make_the_player_jump(clip):
    """Someone jogs at 4 m/s. In three frames the legs are hidden, in five there is no camera."""
    clip = replace(clip, stop=100)
    n = np.arange(100)
    rows = people(person(0, 0, 0, RED, frames=n))
    place = np.stack([n * 4 / 25, np.zeros(100)], 1)
    place[50:53, 1] = 7
    place[20:25] = np.nan
    smooth = _smooth(rows, place, clip)
    assert np.isnan(smooth[20:25]).all() and np.isfinite(np.delete(smooth, range(20, 25), 0)).all()
    assert np.abs(smooth[:, 1][np.isfinite(smooth[:, 1])]).max() < 0.1
    assert np.nanmax(np.abs(smooth[:, 0] - n * 4 / 25)) < 0.1  # also at the ends of the path


def test_a_shot_right_after_the_break(clip):
    """As long before as after with the other ends: the minutes around it say nothing, the shot itself does."""
    clip = replace(clip, stop=400)
    first, second = range(200), range(200, 400)
    rows = people(
        *(person(i, -46 + 2 * i, 5 * i - 15, RED, frames=first) for i in range(6)),
        *(person(10 + i, -38 + 2 * i, 5 * i - 12, WHITE, frames=first) for i in range(6)),
        *(person(20 + i, -46 + 2 * i, 5 * i - 15, WHITE, frames=second) for i in range(6)),
        *(person(30 + i, -38 + 2 * i, 5 * i - 12, RED, frames=second) for i in range(6)),
    )
    fits = {n: Fit(MATRIX, np.array([0, 60, -15.0]), 1.0) for n in range(0, 400, 20)}
    # the ball is nearest to a defender when the shot is seen
    match = assemble(clip, rows, [200], ball_at(-46, -15, range(400)), fits, [Hit(12.0, "shot", 0.9)])
    assert [match.colours[e.team, 0] > 150 for e in match.events] == [False]  # red
    assert match.events[0].goal_x == -52.5


def test_a_penalty(clip):
    """All stand in one line, those who attack a little closer to the goal, and the ball is at the one who shoots."""
    clip = replace(clip, stop=1000)
    play, line = range(800), range(800, 1000)
    rows = people(
        *(person(i, -46 + 2 * i, 5 * i - 15, RED, frames=play) for i in range(6)),
        *(person(10 + i, -38 + 2 * i, 5 * i - 12, WHITE, frames=play) for i in range(6)),
        *(person(20 + i, -34, 5 * i - 15, RED, frames=line) for i in range(6)),
        *(person(30 + i, -36, 5 * i - 12, WHITE, frames=line) for i in range(6)),
        person(40, -41, 0, WHITE, frames=line),
    )
    fits = {n: Fit(MATRIX, np.array([0, 60, -15.0]), 1.0) for n in range(0, 1000, 20)}
    event = assemble(clip, rows, [800], ball_at(-41, 0, range(1000)), fits, [Hit(36.0, "shot", 0.9)]).events[0]
    assert event.player > 0 and event.goal_x == -52.5


@pytest.mark.parametrize("role", [PLAYER, GOALKEEPER])
def test_a_coach_in_the_goalkeepers_colour(clip, fits, squad, role):
    both = people(list(zip(*vars(squad).values())), person(40, -10, 33.5, YELLOW, role=role, frames=range(60)))
    match = assemble(clip, both, [], {}, fits, [])
    coach = match.people.track[match.people.box[:, 3] == 16 * 33.5 + 540][0]
    assert (match.role[coach], match.team[coach]) == (REFEREE, -1)
    assert (match.role == GOALKEEPER).sum() == 1


def test_the_goalkeepers_shirt_settles_who_attacks(clip):
    """Highlights: red defends the left goal, then the right one. In the last scene the teams are mixed up."""
    clip = replace(clip, stop=1000)
    first, second, third = range(200), range(200, 800), range(800, 1000)

    def scene(n, sign, back, front, keeper, frames):
        return (
            *(person(n + i, sign * (46 - 2 * i), 5 * i - 15, back, frames=frames) for i in range(6)),
            *(person(n + 10 + i, sign * (38 - 2 * i), 5 * i - 12, front, frames=frames) for i in range(6)),
            person(n + 20, sign * 51, 0, keeper, role=GOALKEEPER, frames=frames),
        )

    rows = people(*scene(0, -1, RED, WHITE, YELLOW, first), *scene(100, -1, WHITE, RED, BLACK, second), *scene(200, 1, WHITE, RED, YELLOW, third))
    fits = {n: Fit(MATRIX, np.array([0, 60, -15.0]), 1.0) for n in range(0, 1000, 20)}
    by_white = []
    for keep in (True, False):
        used = rows if keep else People(*(v[rows.role != GOALKEEPER] for v in vars(rows).values()))
        match = assemble(clip, used, [200, 800], {}, fits, [Hit(36.0, "shot", 0.9)])
        by_white.append(match.colours[match.events[0].team, 0] > 150)
    assert by_white == [True, False]  # white shoots at the keeper of red; without the keeper nobody can tell


def test_a_referee_who_comes_near_the_goal_does_not_replace_the_goalkeeper(clip, fits):
    """Seen in real clips: the keeper's shirt is a bit like that of a team, the referee's is like nobody's."""
    red = [person(i, -40 + 3 * i, 5 * i - 15, RED) for i in range(6)]
    white = [person(10 + i, -25 + 3 * i, 5 * i - 12, WHITE) for i in range(6)]
    keeper = person(20, -50, 0, [200.0, 128, 128])
    match = assemble(clip, people(*red, *white, keeper, person(30, -36, 4, BLACK, frames=range(60))), [], {}, fits, [])
    at_goal = match.people.track[np.abs(match.place[:, 0] + 50) < 1][0]
    assert (match.role[at_goal], match.team[at_goal]) == (GOALKEEPER, 0)
    assert (match.role == GOALKEEPER).sum() == 1


def test_a_goalkeeper_in_front_of_a_team_mate_on_the_line(clip, fits):
    red = [person(i, -40 + 3 * i, 5 * i - 15, RED) for i in range(6)]
    white = [person(10 + i, -25 + 3 * i, 5 * i - 12, WHITE) for i in range(6)]
    match = assemble(clip, people(*red, *white, person(20, -49, 0, YELLOW), person(6, -52, 1, RED)), [], {}, fits, [])
    keeper, mate = number_at(match, -49, 0), number_at(match, -52, 1)
    assert match.role[[keeper, mate]].tolist() == [GOALKEEPER, PLAYER]
    assert match.team[[keeper, mate]].tolist() == [0, 0]


def test_a_player_taken_for_a_goalkeeper_far_from_the_goal(clip, fits, squad):
    far = people(person(50, 2, 20, RED, role=GOALKEEPER))
    both = People(*(np.concatenate([getattr(squad, f), getattr(far, f)]) for f in squad.__dataclass_fields__))
    match = assemble(clip, both, [], {}, fits, [])
    player = number_at(match, 2, 20)
    assert (match.role[player], match.team[player]) == (PLAYER, 0)


def goalkeepers(*seen, cuts):
    """What `Ends` learns from goalkeepers, each (first frame, shirt, side), 100 frames long."""
    rows = [person(i, 51 * side, 0, shirt, GOALKEEPER, range(n, n + 100)) for i, (n, shirt, side) in enumerate(seen)]
    found = people(*rows)
    place = (found.feet - [960, 540]) / 16
    return found, place, np.full(len(seen), GOALKEEPER), np.full(len(seen), -1), np.array([RED, WHITE]), cuts, 5.0


def test_goalkeepers_shirts_that_say_nothing_for_sure(monkeypatch):
    lime, cuts = [215.0, 100, 185], [100, 200, 300, 400, 500, 600]
    left = {n: 1.0 for n in range(700)}  # red defends the left goal
    monkeypatch.setattr("soccer_vision.match._sides", lambda *_: (np.array(list(left)), np.array(list(left.values()))))
    plain = [(0, YELLOW, -1), (100, YELLOW, -1), (200, BLACK, 1), (300, BLACK, 1)]
    assert Ends(*goalkeepers(*plain, cuts=cuts)).keepers == {0: 0, 1: 0, 2: 0, 3: 0}
    # two alike are one group, and the other group is a stranger who stood on the side of the first
    alike = [(0, YELLOW, -1), (100, YELLOW, -1), (200, YELLOW, -1), (300, YELLOW, -1), (400, lime, 1), (500, BLACK, -1)]
    assert Ends(*goalkeepers(*alike, (600, BLACK, -1), cuts=cuts)).keepers == {}
    # a shot does not confirm itself, so one camera shot of the whole match says nothing
    assert Ends(*goalkeepers(plain[0], plain[2], cuts=cuts)).keepers == {}
    assert Ends(*goalkeepers(*plain, cuts=[])).keepers == {}
    # under a lamp the same shirt is brighter, but another colour is another shirt
    lit, other = [YELLOW[0] + 45, *YELLOW[1:]], [YELLOW[0], YELLOW[1] + 45, YELLOW[2]]
    for shirt, told in (lit, 0), (other, None):
        assert Ends(*goalkeepers(*plain, (400, shirt, -1), cuts=cuts)).keepers.get(4) == told
    # nor does the light decide between two shirts of about one brightness
    plain = [(0, [100.0, 90, 80], -1), (100, [100.0, 90, 80], -1), (200, [160.0, 107, 80], 1), (300, [160.0, 107, 80], 1)]
    assert Ends(*goalkeepers(*plain, (400, [135.0, 90, 80], -1), cuts=cuts)).keepers.get(4) in (0, None)


def test_a_spare_ball_beside_the_pitch_is_not_the_ball(clip, fits, squad):
    """Seen in Dutch and German videos: the ring sat on a ball behind the goal while another was played."""
    spare, waiting = [16 * -30 + 960, 16 * -37 + 540, 0.9], [16 * 10 + 960, 16 * -34.5 + 540, 0.9]
    played = {n: [16 * (-30 + n / 10) + 960, 540, 0.4] for n in range(FRAMES)}
    balls = {n: np.array([spare, played[n]]) for n in range(FRAMES)}
    match = assemble(clip, squad, [], balls, fits, [])
    assert len(match.ball.frame) == FRAMES and np.abs(match.ball_place[:, 1]).max() < 1
    # one that waits for a throw-in lies on the line, or a little behind it
    match = assemble(clip, squad, [], {n: np.array([waiting]) for n in range(FRAMES)}, fits, [])
    assert len(match.ball.frame) == FRAMES
    # and one that rolls along outside is still the ball
    out = {n: np.array([[16 * (-30 + n / 5) + 960, 16 * -37 + 540, 0.9], [960, 540, 0.02]]) for n in range(FRAMES)}
    assert len(assemble(clip, squad, [], out, fits, []).ball.frame) == FRAMES


@pytest.mark.parametrize("spot", [(53.7, -36), (54, 2), (-22, 35.4)], ids=["corner flag", "in the goal", "at someone's feet"])
def test_a_still_ball_in_play_is_kept_when_the_camera_is_placed_a_little_wrong(clip, fits, squad, spot):
    """All three were dropped as spare balls in real matches."""
    near = people(person(60, -21.5, 35, RED))
    everyone = People(*(np.concatenate([getattr(squad, f), getattr(near, f)]) for f in squad.__dataclass_fields__))
    x, y = 16 * spot[0] + 960, 16 * spot[1] + 540
    balls = {n: np.array([[x, y, 0.9], [960, 540, 0.05]]) for n in range(FRAMES)}
    match = assemble(clip, everyone, [], balls, fits, [])
    assert len(match.ball.frame) == FRAMES and np.allclose(match.ball.xy, [x, y])


def test_a_spare_ball_stays_when_nothing_else_can_be_the_ball(clip, fits, squad):
    balls = {n: np.array([[16 * -30 + 960, 16 * -37 + 540, 0.9], [960, 540, 0.001]]) for n in range(FRAMES)}
    assert len(assemble(clip, squad, [], balls, fits, []).ball.frame) == FRAMES


def test_a_shot_with_nobody_in_it_has_no_ball(clip, fits, squad):
    cut = FRAMES // 2
    seen = squad.frame < cut
    players = People(*(getattr(squad, f)[seen] for f in squad.__dataclass_fields__))
    balls = {n: np.array([[960, 540, 0.9]]) for n in range(FRAMES)}
    match = assemble(clip, players, [cut], balls, fits, [])
    assert match.ball.frame.tolist() == list(range(cut))


def test_one_camera_that_runs_on_through_half_time():
    """No cut at the break: the longer half must not decide for the other one."""
    clip = Clip("match", 1920, 1080, 1.0, 0, 1920, 1)
    first, second = range(1200), range(1200, 1920)
    rows = []
    for k, half, side in ((0, first, 1), (100, second, -1)):
        rows += [person(k + i, side * (-40 + 3 * i), 5 * i - 15, RED, frames=half) for i in range(6)]
        rows += [person(k + 10 + i, side * (-25 + 3 * i), 5 * i - 12, WHITE, frames=half) for i in range(6)]
    fits = {n: Fit(MATRIX, np.array([0, 60, -15.0]), 1.0) for n in range(0, 1920, 4)}
    balls = {n: np.array([[16 * -40 * (1 if n < 1200 else -1) + 960, 300, 0.8]]) for n in range(1920)}
    match = assemble(clip, people(*rows), [], balls, fits, [Hit(300.0, "shot", 0.9), Hit(1500.0, "shot", 0.9)])
    assert [e.goal_x for e in match.events] == [-52.5, 52.5]
    assert len({e.team for e in match.events}) == 1 and match.colours[match.events[0].team, 0] > 150  # white both times


def test_a_shirt_that_cannot_be_seen_for_a_while_is_still_the_same_shirt(clip, fits, squad):
    whole = assemble(clip, squad, [], {}, fits, [])
    hidden = (squad.track == 13) & (squad.frame >= 50) & (squad.frame < 150)
    shirt = squad.shirt.copy()
    shirt[hidden] = np.nan
    match = assemble(clip, replace(squad, shirt=shirt), [], {}, fits, [])
    assert match.team.tolist() == whole.team.tolist() and np.array_equal(match.people.track, whole.people.track)


def test_the_shooter_is_the_last_attacker_at_the_ball(clip, fits, squad):
    """The defender in the way is nearest when the shot is timed."""
    balls = {n: np.array([[16 * x + 960, 16 * y + 540, 1.0]]) for n in range(FRAMES) for x, y in [(-25, -12) if n < 95 else (-28, 5)]}
    match = assemble(clip, squad, [], balls, fits, [Hit(4.0, "shot", 0.9)])
    event = match.events[0]
    assert (event.team, event.player) == (1, number_at(match, -25, -12))
    assert np.allclose((event.x, event.y), (-25, -12), atol=0.5)


def test_a_header_without_a_known_player_has_no_place(clip, fits, squad):
    balls = ball_at(10, 20)
    for label, known in ("header", False), ("pass", True):
        event = assemble(clip, squad, [], balls, fits, [Hit(4.0, label, 0.9)]).events[0]
        assert event.player == -1 and np.isfinite(event.x) == known


def test_a_header_is_by_the_head_nearest_to_the_ball(clip, fits, squad):
    """The ball at someone's head is, on the picture, at the feet of whoever stands behind."""
    match = assemble(clip, squad, [], {}, fits, [])
    white = number_at(match, -25, -12)
    balls = {n: np.array([[16 * -25 + 960, 16 * -12 + 540 - 75, 0.9]]) for n in range(FRAMES)}
    event = assemble(clip, squad, [], balls, fits, [Hit(4.0, "header", 0.9)]).events[0]
    assert (event.player, event.team) == (white, 1)
    assert np.allclose((event.x, event.y), (-25, -12), atol=0.5)
