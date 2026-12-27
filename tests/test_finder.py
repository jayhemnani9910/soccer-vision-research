import numpy as np

from soccer_vision.finder import MODELS, BallFinder


def test_without_the_extra_models_the_detector_has_to_do():
    dots = np.random.default_rng(0).integers(0, 255, (45, 80, 3), np.uint8).repeat(8, 0).repeat(8, 1)
    images = [dots, np.roll(dots, 8, axis=1)]
    balls = [np.array([[100.0, 100, 0.4]]), np.zeros((0, 3))]
    seen = BallFinder("cpu", MODELS)(images, balls, [np.zeros((0, 4))] * 2)
    assert [s.ball.tolist() for s in seen] == [[[100, 100, 0.4, 0, 0]], []]
    # the picture moved 8 pixels to the right
    assert np.allclose(seen[1].motion @ [300, 200, 1], [308, 200, 1], atol=0.5)
