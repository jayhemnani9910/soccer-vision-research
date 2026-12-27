import numpy as np
import pytest

from soccer_vision.detect import FrameBoxes, find_ball_colour, yellow_to_white
from soccer_vision.video import open_clip, samples


def test_only_yellow_changes():
    white, grass, red, blue = [250, 250, 250], [50, 140, 60], [30, 30, 200], [200, 60, 40]
    before = np.array([[white, [20, 220, 230], grass, red, blue]], np.uint8)
    after = yellow_to_white(before)
    assert after[0, 1].tolist() == [220, 220, 230]
    assert np.abs(np.delete(after, 1, axis=1).astype(int) - np.delete(before, 1, axis=1)).max() <= 10
    assert before[0, 1, 0] == 20


@pytest.mark.parametrize("plain, repainted, expected", [(0.05, 0.44, True), (0.48, 0.56, False), (0, 0, False), (0, 0.4, True), (0, 0.02, False)])
def test_repaints_only_for_a_yellow_ball(video, plain, repainted, expected):
    class Fake:
        repaint = False

        def look(self, images):
            score = repainted if self.repaint else plain
            ball = np.array([[5, 5, score]]) if score else np.zeros((0, 3))
            return [FrameBoxes(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), ball) for _ in images]

    detector = Fake()
    find_ball_colour(open_clip(video), detector)
    assert detector.repaint is expected


def test_samples_are_spread(video):
    assert len(list(samples(open_clip(video), 5))) == 5
    assert len(list(samples(open_clip(video, 0, 0.12), 40))) == 3
