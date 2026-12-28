import numpy as np

from soccer_vision.ball import ball_path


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


def test_a_guess_is_not_shown():
    assert len(path({n: [(500, 500, 0.1)] for n in range(50)}).frame) == 0
    # but one weak second does not break a good path
    good = {n: [(500, 500, 0.6)] for n in range(100)} | {n: [(500, 500, 0.1)] for n in range(45, 55)}
    assert len(path(good).frame) == 100


def test_evidence_is_weighed_within_the_shot():
    # as good at the ends of a clip as in the middle
    assert len(path({n: [(500, 500, 0.2)] for n in range(100)}).frame) == 100
    # a good shot does not lend its evidence to the next one
    weak = {n: [(500, 500, 0.9 if n < 50 else 0.1)] for n in range(100)}
    assert path(weak, cuts=[50]).frame.tolist() == list(range(50))
    # half a second of ball in a long empty stretch is a guess
    assert len(path({n: [(500, 500, 0.3)] if 40 <= n < 48 else [] for n in range(100)}).frame) == 0


def test_a_short_shot_after_a_cut_keeps_its_ball():
    """Too little evidence to jump there within a shot, but after a cut there is nothing to jump from."""
    candidates = {n: np.array([[100.0 + n, 100, 0.9]]) for n in range(50)}
    candidates |= {n: np.array([[900.0, 500, 0.4]]) for n in range(50, 57)}
    assert ball_path(candidates, 1920, 25, 1, [50]).frame.max() == 56
    assert ball_path(candidates, 1920, 25, 1, []).frame.max() == 49


def test_a_hole_is_filled_in_only_when_the_ball_went_on_slowly():
    """After a jump the two ends are mostly not one ball."""
    for far, filled in (60, True), (400, False):
        frames = {n: [(500, 500, 0.8)] for n in range(20)} | {n: [(500 + far, 500, 0.8)] for n in range(26, 46)}
        found = path(frames).frame.tolist()
        assert {0, 19, 26, 45} <= set(found) and (22 in found) == filled
