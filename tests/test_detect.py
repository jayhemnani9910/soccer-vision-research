import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from soccer_vision.detect import Detector, FrameBoxes, detect, find_ball_colour, yellow_to_white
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


def test_a_yellow_ball_is_known_by_the_pictures_that_tell(video):
    """In a highlights video most pictures have no ball, and what looks like one is as good in both colours."""
    def repaints(*told):
        class Fake:
            repaint = False
            at = {False: 0, True: 0}

            def look(self, images):
                first = self.at[self.repaint]
                self.at[self.repaint] += len(images)
                scores = [told[n][self.repaint] if n < len(told) else 0.3 for n in range(first, first + len(images))]
                return [FrameBoxes(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), np.array([[5, 5, s]])) for s in scores]

        detector = Fake()
        find_ball_colour(open_clip(video), detector)
        return detector.repaint

    yellow, white = (0.1, 0.7), (0.7, 0.1)
    assert repaints(*[yellow] * 5)
    assert not repaints(yellow, yellow)
    assert repaints(*[yellow] * 5, white, white)
    assert not repaints(*[yellow] * 5, *[white] * 5)
    assert not repaints(*[(0.55, 0.6)] * 20)  # a white ball that is a little yellow in the light


def test_a_longer_video_is_looked_at_more(video, monkeypatch):
    asked = []
    monkeypatch.setattr("soccer_vision.detect.samples", lambda clip, count: asked.append(count) or iter(()))
    clip = open_clip(video)
    for seconds in (120, 121):
        detector = SimpleNamespace(repaint=True)
        find_ball_colour(replace(clip, stop=int(clip.start + seconds * clip.fps)), detector)
        assert detector.repaint is False
    assert asked == [40, 80]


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


def test_one_person_seen_as_player_and_as_referee_is_one_box():
    """Seen in a real match: black shirts with yellow socks. The surer box stays, and people close together stay two."""
    detector = object.__new__(Detector)
    detector.ball_class, detector.role_of = 0, {1: 0, 2: 2}
    rows = [[100, 100, 140, 200, 0.8, 2], [101, 100, 140, 201, 0.6, 1], [112, 100, 152, 200, 0.5, 1], [101, 101, 139, 199, 0.4, 0]]
    found = detector._split(np.array(rows, float))
    assert found.roles.tolist() == [2, 0] and np.allclose(found.scores, [0.8, 0.5])
    assert len(found.ball) == 1
    assert len(detector._split(np.zeros((0, 6))).boxes) == 0
    # a box that is left out does not take another one with it
    chain = [[x, 0, x + 100, 100, score, 1] for x, score in ((0, 0.9), (7, 0.8), (14, 0.7))]
    assert np.allclose(detector._split(np.array(chain, float)).scores, [0.9, 0.7])
