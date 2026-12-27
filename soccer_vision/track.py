"""Follow people from frame to frame, and find camera cuts."""

from dataclasses import dataclass

import cv2
import numpy as np

from .detect import FrameBoxes

CUT_ALIGN = 0.3  # a pan only shifts the picture (measured: 0.68 and up); after a cut nothing lines up
CUT_CHANGE = 18.0  # mean change in grey level; pans in the same clips stayed under 12
SHIRT_MIN_PIXELS = 40
MAX_GAIN = 4.0  # deep shade was measured at 3.2; more would turn a black shirt white


@dataclass
class People:
    """One row per box. Rows of one person share a `track`; -1 means not part of any track."""

    frame: np.ndarray
    track: np.ndarray
    box: np.ndarray  # x1 y1 x2 y2
    score: np.ndarray
    role: np.ndarray  # index into detect.ROLES
    shirt: np.ndarray  # median Lab colour as if all stood in the same light, nan when the crop is too small

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def feet(self) -> np.ndarray:
        """Middle of the bottom edge of each box."""
        return np.column_stack([(self.box[:, 0] + self.box[:, 2]) / 2, self.box[:, 3]])


def rows_by(labels: np.ndarray) -> dict[int, np.ndarray]:
    """Row numbers for each label, in order."""
    order = np.argsort(labels, kind="stable")
    values, starts = np.unique(labels[order], return_index=True)
    return dict(zip(values.tolist(), np.split(order, starts[1:])))


class CutFinder:
    def __init__(self):
        self.last = None
        self.window = cv2.createHanningWindow((160, 90), cv2.CV_32F)

    def __call__(self, image: np.ndarray) -> bool:
        small = cv2.cvtColor(cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        last, self.last = self.last, small.astype(np.float32)
        if last is None or np.abs(self.last - last).mean() < CUT_CHANGE:
            return False
        _, align = cv2.phaseCorrelate(last, self.last, self.window)
        return align < CUT_ALIGN


def shirt_colour(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Median Lab colour of the upper body, leaving out grass."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = image[max(0, int(y1 + 0.15 * h)) : int(y1 + 0.5 * h), max(0, int(x1 + 0.2 * w)) : int(x1 + 0.8 * w)]
    if crop.shape[0] * crop.shape[1] < SHIRT_MIN_PIXELS:
        return np.full(3, np.nan)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    shirt = ~((hsv[:, 0] > 32) & (hsv[:, 0] < 88) & (hsv[:, 1] > 60))
    # a green shirt looks like grass: then use the whole crop
    return np.median(lab[shirt] if shirt.mean() > 0.25 else lab, axis=0)


def grass_light(image: np.ndarray, box: np.ndarray) -> float:
    """How bright the grass at someone's feet is (0 to 255), nan when there is too little of it."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = image[max(0, int(y2 - 0.15 * h)) : int(y2 + 0.15 * h) + 1, max(0, int(x1 - w)) : int(x2 + w) + 1]
    if crop.shape[0] * crop.shape[1] < SHIRT_MIN_PIXELS:
        return np.nan
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] > 25) & (hsv[:, 0] < 95) & (hsv[:, 1] > 40)
    return np.median(hsv[grass, 2]) if grass.mean() > 0.3 else np.nan


def even_light(shirts: np.ndarray, grass: np.ndarray) -> np.ndarray:
    """The shirts as they would look on sunlit grass. In the shade a white shirt is as dark as a black one."""
    known = ~np.isnan(shirts[:, 0])
    if not known.any() or np.isnan(grass).all():
        return shirts
    sunlit = np.nanpercentile(grass, 80)
    gain = np.where(np.isnan(grass), 1, np.clip(sunlit / np.maximum(grass, 1), 0.5, MAX_GAIN))[known]
    lab = (shirts[known] - [0, 128, 128]) / [2.55, 1, 1]
    colour = cv2.cvtColor(lab[None].astype(np.float32), cv2.COLOR_LAB2RGB) * gain[None, :, None].astype(np.float32)
    even = shirts.copy()
    even[known] = cv2.cvtColor(np.minimum(colour, 1), cv2.COLOR_RGB2LAB)[0] * [2.55, 1, 1] + [0, 128, 128]
    return even


class Tracker:
    """Tracks people one frame at a time and remembers every box."""

    def __init__(self, rate: float):
        self.rate = rate
        self.blocks = []  # one tuple of arrays per frame
        self.grass = []
        self.cuts = []
        self.is_cut = CutFinder()
        self.first_id = 0  # ids start again after a cut, so they are shifted
        self.next_id = 0
        self._restart()

    def _restart(self):
        from trackers import BoTSORTTracker

        self.tracker = BoTSORTTracker(
            frame_rate=self.rate,
            lost_track_buffer=120,  # 4 seconds: the library counts these at 30 fps and scales them itself
            track_activation_threshold=0.5,
            high_conf_det_threshold=0.4,
            minimum_iou_threshold_first_assoc=0.1,
            cmc_downscale=3,  # a third faster than 2 and just as good on labelled clips; 4 is worse
        )

    def starts_shot(self, n: int, image: np.ndarray) -> bool:
        """Call for every frame, before update. After a cut everyone gets a new track."""
        if not self.is_cut(image):
            return False
        # nobody can be followed through a cut
        self.cuts.append(n)
        self.first_id = self.next_id
        self._restart()
        return True

    def state(self) -> tuple:
        """All there is to keep at the start of a shot."""
        return self.blocks, self.grass, self.cuts, self.next_id

    def go_on(self, state: tuple) -> None:
        self.blocks, self.grass, self.cuts, self.next_id = state
        self.first_id = self.next_id

    def update(self, n: int, image: np.ndarray, found: FrameBoxes) -> None:
        import supervision as sv

        people = sv.Detections(
            xyxy=found.boxes.astype(np.float32), confidence=found.scores.astype(np.float32), class_id=found.roles
        )
        people = self.tracker.update(people, image)
        keep = people.tracker_id >= 0
        if not keep.any():
            return
        box = people.xyxy[keep]
        track = self.first_id + people.tracker_id[keep]
        self.next_id = max(self.next_id, track.max() + 1)
        shirts = np.array([shirt_colour(image, b) for b in box], np.float32)
        self.grass += [grass_light(image, b) for b in box]
        self.blocks.append((np.full(len(box), n), track, box, people.confidence[keep], people.class_id[keep], shirts))

    def people(self) -> People:
        if not self.blocks:
            none = np.zeros(0, int)
            return People(none, none, np.zeros((0, 4)), np.zeros(0), none, np.zeros((0, 3)))
        people = People(*(np.concatenate(column) for column in zip(*self.blocks)))
        people.shirt = even_light(people.shirt, np.array(self.grass))
        return people
