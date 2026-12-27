"""A made-up match with known answers, so the tests need no model files and no graphics card."""

import cv2
import numpy as np
import pytest

from soccer_vision.ground import Fit
from soccer_vision.track import People
from soccer_vision.video import Clip

FPS = 25
FRAMES = 200
RED, WHITE, YELLOW, BLACK = [100.0, 180, 160], [230.0, 128, 128], [220.0, 110, 210], [10.0, 128, 128]
# metres to pixels: straight down from above, 16 pixels per metre
MATRIX = np.array([[16.0, 0, 960], [0, 16.0, 540], [0, 0, 1]])


@pytest.fixture
def clip():
    return Clip("match.mp4", 1920, 1080, float(FPS), 0, FRAMES, 1)


@pytest.fixture
def fits():
    return {n: Fit(MATRIX, np.array([0, 60, -15]), 1.0) for n in range(0, FRAMES, 10)}


def person(track, x, y, shirt, role=0, frames=range(FRAMES)):
    """Rows for someone standing at (x, y) metres."""
    px, py = 16 * x + 960, 16 * y + 540
    box = [px - 15, py - 80, px + 15, py]
    return [(n, track, box, 0.9, role, shirt) for n in frames]


def people(*persons):
    rows = sorted((row for p in persons for row in p), key=lambda row: row[0])
    return People(*(np.array(column) for column in zip(*rows)))


@pytest.fixture
def squad():
    """Red (team 0, darker) defends the left goal. Track 20 is their keeper, 30 the referee."""
    red = [person(i, -40 + 3 * i, 5 * i - 15, RED) for i in range(6)]
    white = [person(10 + i, -25 + 3 * i, 5 * i - 12, WHITE) for i in range(6)]
    # the detector calls keepers and referees players
    return people(*red, *white, person(20, -50, 0, YELLOW), person(30, 0, 0, BLACK))


@pytest.fixture
def video(tmp_path):
    """Two seconds of a plain green picture, a cut, then one second of blue."""
    path = tmp_path / "video.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (320, 180))
    for n in range(75):
        image = np.full((180, 320, 3), (40, 140, 40) if n < 50 else (160, 60, 20), np.uint8)
        cv2.putText(image, str(n), (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        writer.write(image)
    writer.release()
    return path
