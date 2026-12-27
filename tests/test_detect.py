import time

import numpy as np
import pytest

from soccer_vision.detect import FrameBoxes, detect, find_ball_colour, yellow_to_white
from soccer_vision.motion import Motion
from soccer_vision.pick import Seen
from soccer_vision.track import Tracker
from soccer_vision.video import ahead, open_clip, samples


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


def test_a_track_goes_on_when_the_camera_swings():
    """The picture jumps 200 pixels: only the camera's movement tells that it is the same person."""
    tracks = {}
    for jump in (0, 200):
        tracker = Tracker(25)
        for n in range(20):
            shift = 200 if n >= 10 else 0
            motion = np.eye(3)
            motion[0, 2] = jump if n == 10 else 0
            box = np.array([[300.0 + shift, 200, 340 + shift, 300]])
            seen = Seen(np.zeros((0, 5)), box, motion)
            tracker.update(n, np.zeros((720, 1280, 3), np.uint8), FrameBoxes(box, np.array([0.9]), np.array([0]), np.zeros((0, 3)), seen))
        tracks[jump] = len(np.unique(tracker.people().track))
    assert tracks == {0: 2, 200: 1}


def test_only_a_few_pictures_are_held_at_once():
    """The steps run side by side. When the last one is slow, reading must wait, or a whole match ends up in memory."""
    read = []

    class Endless:
        start, stop, step, fps = 0, 1000, 1, 25.0

        def frames(self):
            for n in range(self.stop):
                read.append(n)
                yield n, np.zeros((36, 64, 3), np.uint8)

    empty = FrameBoxes(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), np.zeros((0, 3)))
    results = ahead(detect(Endless(), lambda images, moves: [empty] * len(images), Motion()))
    for _ in range(20):
        next(results)
    time.sleep(0.5)  # time enough to read far too much
    held = len(read) - 20
    results.close()
    assert held <= 40
