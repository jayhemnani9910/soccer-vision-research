"""People and ball in every frame, with a ready-made football detector."""

from dataclasses import dataclass

import numpy as np

from .video import Clip, ahead, samples, with_progress
from .weights import fetch

IMAGE_SIZE = 1280
BATCH = 4
PEOPLE_MIN = 0.1  # the tracker uses weak boxes to keep a track alive, never to start one
BALL_MIN = 0.05  # the ball path decides which weak candidates are real
LOOKS = 40  # pictures to look at before deciding on the colour of the ball
YELLOW = 1.5  # repainted, a yellow ball scored 2.7 to 9 times as high; white ones 0.7 to 1.2 times
ROLES = ("player", "goalkeeper", "referee")


@dataclass
class FrameBoxes:
    boxes: np.ndarray  # (n, 4) x1 y1 x2 y2
    scores: np.ndarray  # (n,)
    roles: np.ndarray  # (n,) index into ROLES
    ball: np.ndarray  # (m, 3) centre x, centre y, score


class Detector:
    def __init__(self, device: str):
        from ultralytics import YOLO

        self.model = YOLO(fetch("detector"))
        self.device = device
        self.repaint = False
        names = {i: n.lower() for i, n in self.model.names.items()}
        self.role_of = {i: ROLES.index(n) for i, n in names.items() if n in ROLES}
        self.ball_class = next(i for i, n in names.items() if n == "ball")

    def __call__(self, images: list[np.ndarray]) -> list[FrameBoxes]:
        if self.repaint:
            images = [yellow_to_white(image) for image in images]
        found = self.model.predict(
            images, imgsz=IMAGE_SIZE, conf=BALL_MIN, device=self.device, quantize=None if self.device == "cpu" else 16, verbose=False
        )
        return [self._split(r.boxes) for r in found]

    def _split(self, b) -> FrameBoxes:
        boxes, scores = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
        classes = b.cls.cpu().numpy().astype(int)
        people = (classes != self.ball_class) & (scores >= PEOPLE_MIN)
        ball = classes == self.ball_class
        centre = (boxes[ball, :2] + boxes[ball, 2:]) / 2
        return FrameBoxes(
            boxes[people],
            scores[people],
            np.array([self.role_of[c] for c in classes[people]], int),
            np.column_stack([centre, scores[ball]]),
        )


def yellow_to_white(image: np.ndarray) -> np.ndarray:
    """Raise blue to the smaller of green and red. Yellow turns white; green, red, blue and white stay."""
    image = image.copy()
    image[..., 0] = np.maximum(image[..., 0], np.minimum(image[..., 1], image[..., 2]))
    return image


def find_ball_colour(clip: Clip, detector: Detector) -> None:
    """The detector only learned white balls. Repaint every picture if that shows the ball much better."""
    score = {}
    images = list(samples(clip, LOOKS))
    for detector.repaint in (False, True):
        found = [f for i in range(0, len(images), BATCH) for f in detector(images[i : i + BATCH])]
        score[detector.repaint] = sum(f.ball[:, 2].max(initial=0) for f in found)
    detector.repaint = bool(score[True] > YELLOW * score[False])
    if detector.repaint:
        print("  yellow ball: looking for it on repainted pictures", flush=True)


def detect(clip: Clip, detector: Detector):
    """Yield (frame number, image, FrameBoxes) for every frame of the clip."""
    batch = []
    for item in with_progress(ahead(clip.frames()), clip):
        batch.append(item)
        if len(batch) == BATCH:
            yield from _run(batch, detector)
            batch = []
    if batch:
        yield from _run(batch, detector)


def _run(batch, detector):
    for (n, image), found in zip(batch, detector([image for _, image in batch])):
        yield n, image, found
