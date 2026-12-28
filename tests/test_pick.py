import numpy as np

from soccer_vision.pick import Seen, merge, weigh

CROWD = np.array([[x, 500, x + 40, 600] for x in (300, 700, 1100, 1500)], float)
STILL = np.eye(3)


def look(*balls, people=CROWD, motion=STILL):
    return Seen(np.array(balls, float).reshape(-1, 5), people, motion)


def test_one_ball_seen_by_two_models_is_one_candidate():
    found = merge([np.array([[100, 100, 0.3]]), np.array([[104, 100, 0.2], [900, 500, 0.4]]), np.zeros((0, 3))], 1)
    assert found.tolist() == [[100, 100, 0.3, 0.2, 0], [900, 500, 0, 0.4, 0]]
    assert merge([np.zeros((0, 3))] * 3, 1).shape == (0, 5)


def test_a_lamp_is_less_likely_than_a_ball():
    chance = weigh({0: look([960, 40, 0.3, 0, 0], [980, 560, 0.3, 0, 0])}, [], 1920, 25)[0]
    assert chance[:, :2].tolist() == [[960, 40], [980, 560]]
    assert chance[1, 2] > 3 * chance[0, 2]


def test_a_steady_trail_makes_a_ball_more_likely():
    moving = {n: look([400 + 12 * n, 400, 0.1, 0, 0.3]) for n in range(20)}
    alone = weigh({10: moving[10]}, [], 1920, 25)[10][0, 2]
    assert weigh(moving, [], 1920, 25)[10][0, 2] > 3 * alone
    # what was there before a cut says nothing about the ball after it
    assert weigh(moving, [10], 1920, 25)[10][0, 2] < weigh(moving, [], 1920, 25)[10][0, 2]


def test_the_trail_holds_while_the_camera_moves():
    still = {n: look([400 + 12 * n, 400, 0.1, 0, 0.3]) for n in range(20)}
    pan = np.array([[1, 0, 60.0], [0, 1, 0], [0, 0, 1]])
    moved = {n: look([400 + 72 * n, 400, 0.1, 0, 0.3], people=CROWD + [60 * n, 0] * 2, motion=pan) for n in range(20)}
    assert np.isclose(weigh(moved, [], 1920, 25)[10][0, 2], weigh(still, [], 1920, 25)[10][0, 2], rtol=0.01)


def test_picture_size_does_not_matter():
    big = {n: look([400 + 12 * n, 400, 0.1, 0, 0.3]) for n in range(20)}
    small = {n: look([200 + 6 * n, 200, 0.1, 0, 0.3], people=CROWD / 2) for n in range(20)}
    assert np.isclose(weigh(small, [], 960, 25)[10][0, 2], weigh(big, [], 1920, 25)[10][0, 2], rtol=0.01)


def test_nothing_seen():
    assert weigh({}, [], 1920, 25) == {}
    empty = weigh({0: look(people=np.zeros((0, 4))), 1: look([5, 5, 0.9, 0, 0], people=np.zeros((0, 4)))}, [], 1920, 25)
    assert [v.shape for v in empty.values()] == [(0, 3), (1, 3)]


def test_a_hard_pass_leaves_a_trail_in_quick_mode_too():
    """40 pixels a frame at 25 frames a second is 80 between the pictures that quick mode looks at."""
    quick = {n: look([200 + 80 * n, 400, 0.1, 0, 0.3]) for n in range(20)}
    alone = weigh({10: quick[10]}, [], 1920, 12.5)[10][0, 2]
    assert weigh(quick, [], 1920, 12.5)[10][0, 2] > 3 * alone


def test_a_spot_in_the_scoreboard_is_not_the_ball():
    """Seen in Bundesliga videos. The camera pans all the time, and the ball rolls over the pitch."""
    pan = np.array([[1, 0, 4.0], [0, 1, 0], [0, 0, 1]])
    shake = [0, 5, -4, 3, -5]
    balls = {n: look([334 + shake[n % 5], 157, 0, 0, 0.7], [600 + 3 * n % 700, 700, 0.3, 0, 0], motion=pan) for n in range(600)}
    assert all(len(found) == 1 and found[0, 1] == 700 for found in weigh(balls, [], 1920, 25).values())


def test_a_ball_that_the_camera_follows_stays():
    """In a real match the filter for scoreboards took out the ball in the middle of the pitch."""
    pan = np.array([[1, 0, 4.0], [0, 1, 0], [0, 0, 1]])
    balls = {n: look([900 + 10 * np.sin(n), 600, 0.3, 0, 0], motion=pan) for n in range(600)}
    assert all(len(found) == 1 for found in weigh(balls, [], 1920, 25).values())
