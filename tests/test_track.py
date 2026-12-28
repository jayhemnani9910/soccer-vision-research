import cv2
import numpy as np
from conftest import people, person

from soccer_vision.teams import judge_shirts
from soccer_vision.track import CutFinder, even_light, grass_at_feet, pick_shirts, shirt_colours


def picture(shade):
    """Grass with a white and a black shirt on it, as dark as `shade` says (1 is full sun)."""
    image = np.full((200, 300, 3), (60, 160, 90), np.uint8)
    image[40:140, 60:100] = 220
    image[40:140, 200:240] = 40
    light = (image / 255.0) ** 2.2 * shade
    return (light ** (1 / 2.2) * 255).astype(np.uint8)


def test_shade_does_not_turn_white_into_black():
    boxes = [np.array([60, 40, 100, 140]), np.array([200, 40, 240, 140])]
    sun, shade = picture(1), picture(0.1)
    raw = pick_shirts(np.array([shirt_colours(image, b, grass_at_feet(image, b)) for image in (sun, shade) for b in boxes], np.float32))
    grass = np.array([grass_at_feet(image, b)[0] for image in (sun, shade) for b in boxes])
    assert raw[2, 0] < raw[0, 0] / 2
    even = even_light(raw, grass)
    assert np.allclose(even[0], even[2], atol=6)
    assert np.allclose(even[1], even[3], atol=6)


def test_black_shirt_in_deep_shade_stays_dark():
    shirts = np.array([[25, 128, 128], [25, 128, 128]], np.float32)
    assert even_light(shirts, np.array([150, 8]))[1, 0] < 128  # nearer black than white


def test_unknown_grass_and_shirt_are_left_alone():
    shirts = np.array([[100, 128, 128], [np.nan] * 3], np.float32)
    assert np.allclose(even_light(shirts, np.array([np.nan, 100])), shirts, atol=1, equal_nan=True)
    assert np.isnan(grass_at_feet(np.full((200, 200, 3), 128, np.uint8), np.array([50, 50, 90, 150]))).all()
    assert np.allclose(even_light(shirts, np.full(2, np.nan)), shirts, equal_nan=True)


def test_a_green_and_white_shirt_is_not_white():
    """The green of a kit is not the green of the grass, so it counts when a team wears it."""
    image = np.full((200, 300, 3), (20, 150, 100), np.uint8)
    image[40:140, 60:100] = (70, 130, 30)
    image[40:140, 72:84] = 230  # white number and stripes
    image[40:140, 200:240] = 230
    green, white = np.array([60, 40, 100, 140]), np.array([200, 40, 240, 140])
    look = lambda box: shirt_colours(image, box, grass_at_feet(image, box))
    two_teams = pick_shirts(np.array([look(green), look(white)]))
    assert two_teams[0, 1] < 110 and abs(two_teams[1, 1] - 128) < 3
    image[60:90, 60:66] = (20, 150, 100)  # grass showing next to the body still does not count
    assert np.allclose(pick_shirts(np.array([look(green), look(white)])), two_teams)
    # one green shirt among many others is no team
    assert np.allclose(pick_shirts(np.array([look(green)] + [look(white)] * 9))[0, 1:], 128, atol=3)


def test_close_team_colours_do_not_make_everyone_odd():
    colours = np.array([[170.0, 110, 151], [200, 126, 127]])
    shirts = people(person(0, 0, 0, colours[0]), person(1, 5, 0, [238.0, 128, 126]), person(2, 10, 0, [140.0, 175, 152]))
    assert judge_shirts(shirts, colours)[0].tolist() == [False, False, True]


def test_a_shaky_close_up_is_one_shot():
    """Seen in a real match: 22 cuts in 1.6 seconds of one goalkeeper's face."""
    random = np.random.default_rng(0)
    calm, other, *shaky = (np.repeat(random.integers(0, 255, (90, 160, 1), np.uint8), 3, axis=2) for _ in range(14))
    frames = [calm] * 5 + [other] * 5 + shaky + [shaky[-1]] * 5 + [calm]
    is_cut = CutFinder(25)
    # a plain cut, the one to the shaky shot, and one after it all calmed down
    assert [n for n, frame in enumerate(frames) if is_cut(frame)] == [5, 10, 27]


def scene(seed, colour):
    """A picture with detail in it, mostly of one colour."""
    detail = np.random.default_rng(seed).integers(0, 60, (90, 160, 1), np.uint8)
    return np.uint8(detail + np.array(colour))


def cuts_in(frames):
    is_cut = CutFinder(25)
    return [n for n, frame in enumerate(frames) if is_cut(frame)]


def test_a_cut_out_of_a_shaky_close_up():
    """Every frame changes a lot, but only the cut changes the colours."""
    shaky = [scene(n, (0, 0, 190)) for n in range(10)]
    # nothing comes before the very first change, so that one counts too
    assert cuts_in([*shaky, *[scene(99, (0, 120, 0))] * 5]) == [1, 10]


def test_a_logo_wiped_in_around_a_replay():
    live, logo, replay = scene(1, (0, 120, 0)), scene(2, (190, 40, 0)), scene(3, (0, 60, 190))

    def wipe(a, b):
        return [np.hstack([b[:, : 10 * k], a[:, 10 * k :]]) for k in range(1, 17)]

    cuts = cuts_in([live] * 20 + wipe(live, logo) + [logo] * 15 + wipe(logo, replay) + [replay] * 20)
    assert len(cuts) == 2
    assert 20 < cuts[0] < 40 and 51 < cuts[1] < 71


def test_the_camera_adapting_to_shade_is_not_a_cut():
    picture = scene(1, (60, 150, 90))
    assert cuts_in([np.uint8(picture * light) for light in np.linspace(1, 0.45, 25)]) == []


def test_a_fade_between_two_shots_of_the_same_grass():
    """The colours stay the same, so only the mix of two pictures gives it away."""
    big = np.random.default_rng(5).integers(20, 200, (12, 60), np.uint8)
    big = cv2.cvtColor(cv2.resize(big, (900, 180), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    one, two = big[:, :160].copy(), big[:, 600:760].copy()
    fade = [cv2.addWeighted(one, 1 - k / 8, two, k / 8, 0) for k in range(1, 8)]
    assert len(found := cuts_in([one] * 20 + fade + [two] * 20)) == 1 and 20 < found[0] < 32
    for speed in (1, 2, 4):
        assert cuts_in([big[:, speed * n : speed * n + 160].copy() for n in range(100)]) == []
    is_cut = CutFinder(2)
    assert any([is_cut(picture) for picture in (one, one, one, fade[3], two, two)])
