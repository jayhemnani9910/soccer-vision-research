"""People and ball in every frame, with a ready-made football detector."""

from contextlib import closing
from dataclasses import dataclass
from itertools import islice

import numpy as np

from .motion import Motion
from .pick import Seen
from .video import Clip, ahead, samples, with_progress

BATCH = 3  # the ball finder looks at three frames at once
PEOPLE_MIN = 0.1  # the tracker uses weak boxes to keep a track alive, never to start one
PEOPLE_SURE = 0.3  # these help to tell the ball from everything else
BALL_MIN = 0.05  # the ball path decides which weak candidates are real
LOOKS = 40, 80  # pictures to look at before deciding on the colour of the ball, in a short and in a longer video
LONGER_S = 120
BALL_SURE = 0.4  # only pictures with such a score count, plain or repainted: in the others there may be no ball
SURE_LOOKS = 3
YELLOW = 1.2  # repainted, a yellow ball scored 1.37 to 48 times as high (6 videos); white ones 0.7 to 1.09 times (18 videos)
ONE_PERSON = 0.85  # two boxes that share more are one person seen as a player and as a referee (labels: 4 of 37,909 people)
ROLES = ("player", "goalkeeper", "referee")


@dataclass
class FrameBoxes:
    boxes: np.ndarray  # (n, 4) x1 y1 x2 y2
    scores: np.ndarray  # (n,)
    roles: np.ndarray  # (n,) index into ROLES
    ball: np.ndarray  # (m, 3) centre x, centre y, score
    seen: Seen | None = None  # the same from all ball models, for telling which one is the ball


class Detector:
    def __init__(self, device: str, without: tuple[str, ...] = (), fast: bool = False):
        from .finder import BallFinder
        from .yolo import Yolo

        self.model = Yolo("detector", device, fast)
        self.device = device
        self.repaint = False
        self.finder = BallFinder(device, without, fast)
        self.role_of = {i: ROLES.index(n) for i, n in self.model.names.items() if n in ROLES}
        self.ball_class = next(i for i, n in self.model.names.items() if n == "ball")

    def __call__(self, images: list[np.ndarray], moves: list[np.ndarray]) -> list[FrameBoxes]:
        """Everything in a few frames that follow each other. `moves` is how the camera moved before each."""
        pictures = self._upload(images)
        found = self._look(pictures)
        people = [f.boxes[f.scores >= PEOPLE_SURE] for f in found]
        for one, seen in zip(found, self.finder(pictures, moves, [f.ball for f in found], people)):
            one.seen = seen
        return found

    def look(self, images: list[np.ndarray]) -> list[FrameBoxes]:
        """People and ball by the detector alone."""
        return self._look(self._upload(images))

    def _upload(self, images: list[np.ndarray]):
        from .yolo import upload

        return upload([yellow_to_white(image) for image in images] if self.repaint else images, self.device)

    def _look(self, pictures) -> list[FrameBoxes]:
        return [self._split(rows) for rows in self.model(pictures, BALL_MIN)]

    def _split(self, rows: np.ndarray) -> FrameBoxes:
        boxes, scores, classes = rows[:, :4], rows[:, 4], rows[:, 5].astype(int)
        people = (classes != self.ball_class) & (scores >= PEOPLE_MIN)
        people[people] = _once(boxes[people])
        ball = classes == self.ball_class
        centre = (boxes[ball, :2] + boxes[ball, 2:]) / 2
        return FrameBoxes(
            boxes[people],
            scores[people],
            np.array([self.role_of[c] for c in classes[people]], int),
            np.column_stack([centre, scores[ball]]),
        )


def _once(boxes: np.ndarray) -> np.ndarray:
    """False for a box that lies on an earlier one that is kept, which is the surer of the two."""
    corner = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:]) - np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    shared = corner.clip(0).prod(axis=2)
    size = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    same = shared > ONE_PERSON * (size[:, None] + size - shared)
    kept = np.ones(len(boxes), bool)
    for i in range(len(boxes)):
        kept[i] = not (same[i, :i] & kept[:i]).any()
    return kept


def yellow_to_white(image: np.ndarray) -> np.ndarray:
    """Raise blue to the smaller of green and red. Yellow turns white; green, red, blue and white stay."""
    image = image.copy()
    image[..., 0] = np.maximum(image[..., 0], np.minimum(image[..., 1], image[..., 2]))
    return image


def find_ball_colour(clip: Clip, detector: Detector) -> None:
    """The detector only learned white balls. Repaint every picture if that shows the ball much better."""
    sure = []
    images = samples(clip, LOOKS[(clip.stop - clip.start) / clip.fps > LONGER_S])
    while group := list(islice(images, BATCH)):
        best = []
        for detector.repaint in (False, True):
            best.append(np.array([f.ball[:, 2].max(initial=0) for f in detector.look(group)]))
        sure += [pair for pair in zip(*best) if max(pair) >= BALL_SURE]
    white, yellow = np.sum(sure, axis=0) if sure else (0, 0)
    detector.repaint = bool(len(sure) >= SURE_LOOKS and yellow > YELLOW * white)
    if detector.repaint:
        print("  yellow ball: looking for it on repainted pictures", flush=True)


def detect(clip: Clip, detector: Detector, motion: Motion, start: int | None = None):
    """Yield (frame number, image, FrameBoxes) for every frame of the clip, or from frame `start` on."""
    pictures = clip.frames(first=start) if start else clip.frames()
    # three things at once: reading, how the camera moves, and the models
    frames = ahead((n, image, motion(image)) for n, image in ahead(pictures))
    with closing(with_progress(frames, clip)) as frames:
        while batch := list(islice(frames, BATCH)):
            numbers, images, moves = zip(*batch)
            yield from zip(numbers, images, detector(list(images), list(moves)))
