import numpy as np

from soccer_vision.track import even_light, grass_light, shirt_colour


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
    raw = np.array([shirt_colour(image, b) for image in (sun, shade) for b in boxes], np.float32)
    grass = np.array([grass_light(image, b) for image in (sun, shade) for b in boxes])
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
    assert np.isnan(grass_light(np.full((200, 200, 3), 128, np.uint8), np.array([50, 50, 90, 150])))
    assert np.allclose(even_light(shirts, np.full(2, np.nan)), shirts, equal_nan=True)
