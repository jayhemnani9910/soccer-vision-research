import numpy as np
from conftest import RED, people, person

from soccer_vision.ball import ball_path, without_lamps


def path(candidates, cuts=()):
    found = {n: np.array(c, float).reshape(-1, 3) for n, c in candidates.items()}
    return ball_path(found, 1920, 25, 1, list(cuts))


def test_follows_the_ball_past_a_stronger_flash_elsewhere():
    frames = {n: [(100 + 5 * n, 500, 0.4)] for n in range(30)}
    frames[10].append((1700, 100, 0.9))
    ball = path(frames)
    assert len(ball.frame) == 30
    assert ball.xy[10].tolist() == [150, 500]


def test_short_hole_is_filled_and_marked():
    ball = path({n: [(100 + 5 * n, 500, 0.6)] for n in range(30) if not 10 <= n < 15})
    assert ball.frame.tolist() == list(range(30))
    assert np.flatnonzero(~ball.seen).tolist() == [10, 11, 12, 13, 14]
    assert np.allclose(ball.xy[12], [160, 500])


def test_long_hole_and_cut_are_not_filled():
    frames = {n: [(500, 500, 0.6)] for n in range(100) if not 30 <= n < 60}
    assert not set(range(30, 60)) & set(path(frames).frame.tolist())
    frames = {n: [(500, 500, 0.6)] for n in range(60) if not 28 <= n < 33}
    ball = path(frames, cuts=[30])
    assert ball.seen.all()
    assert len(ball.frame) == 55


def test_jump_too_fast_for_a_ball_is_not_filled():
    frames = {n: [(0, 500, 0.9)] for n in range(8)} | {n: [(1800, 500, 0.9)] for n in range(11, 30)}
    ball = path(frames)
    assert ball.seen.all()
    assert not {8, 9, 10} & set(ball.frame.tolist())


def test_no_ball():
    assert len(path({0: [], 1: []}).frame) == 0
    assert len(path({}).frame) == 0


def test_lamp_above_the_pitch_is_dropped():
    crowd = people(*(person(i, 5 * i, 0, RED, frames=range(3)) for i in range(4)))
    lamp, ball = (960, 40, 0.5), (980, 530, 0.3)
    kept = without_lamps({0: np.array([lamp, ball]), 7: np.array([lamp])}, crowd)
    assert kept[0].tolist() == [list(ball)]
    assert len(kept[7]) == 1  # nobody in view, so nothing to compare with
