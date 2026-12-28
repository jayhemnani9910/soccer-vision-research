"""Follow people from frame to frame, and find camera cuts."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .detect import FrameBoxes

CUT_ALIGN = 0.3  # after a cut nothing lines up
PAN_ALIGN = 0.65  # a pan only shifts the picture (measured: 0.68 and up)
CUT_CHANGE = 18.0  # mean change in grey level; pans in the same clips stayed under 12
CUT_JUMP = 1.5  # times the change of the frames just before; a shaky close-up changes as much all the time (up to 1.2)
CUT_BEFORE = 4  # frames
CUT_COLOURS = 0.3  # share of the picture in other colours; the frames of a shaky close-up stayed under 0.28
SLOW_CUT_S = 0.5  # a wipe or fade: no frame jumps, but after this long most of the picture has other colours
SLOW_CUT = 0.7  # found 141 of 142 edges of replay logos in a whole match
FADE_S = 0.16  # to the middle of a fade and as long again
FADE_CHANGE = 14.0  # mean change in grey level over both halves
FADE_LEFT = 0.1  # share of the change that a mix of both ends does not explain; fades left 0.10 at most, fast pans 0.11 and up
SHIRT_MIN_PIXELS = 40
GRASS_LIKE = 10  # Lab a and b: green this close to the grass at someone's feet is grass, other green may be a shirt
GREEN_SHIRT = 0.3  # this much of such green makes a green shirt
GREEN_KIT = 0.25  # share of green shirts when a team wears green (measured: 0.43 and up; without such a team 0.13 at most)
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
    """Tells when another shot starts: at once, or faded or wiped in, as with the logo around a replay."""

    def __init__(self, rate: float):
        self.last = None
        self.shaking = deque([0.0], CUT_BEFORE)
        self.half = max(1, round(FADE_S * rate))
        self.before = deque(maxlen=max(2 * self.half + 1, round(SLOW_CUT_S * rate) + 1))  # grey picture and colours
        self.window = cv2.createHanningWindow((160, 90), cv2.CV_32F)

    def __call__(self, image: np.ndarray) -> bool:
        small = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
        last, self.last = self.last, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.before.append((self.last, _colours(small)))
        if last is None or not (self._jumps(last) or self._slowly_changed() or self._faded()):
            return False
        now = self.before.pop()
        self.before.clear()
        self.before.append(now)
        return True

    def _slowly_changed(self) -> bool:
        (old, old_colours), (new, new_colours) = self.before[0], self.before[-1]
        if len(self.before) < self.before.maxlen or _other_colours(old_colours, new_colours) < SLOW_CUT:
            return False
        # when the camera adapts to sun or shade all colours change, but the picture stays where it was
        return self._align(old, new) < CUT_ALIGN

    def _faded(self) -> bool:
        """In a fade the picture halfway is a mix of the one before and the one after. In a pan it is not."""
        if len(self.before) <= 2 * self.half:
            return False
        sharp = [self.before[i][0] for i in (-1 - 2 * self.half, -1 - self.half, -1)]
        old, middle, new = (cv2.GaussianBlur(picture, (0, 0), 1.5) for picture in sharp)
        if np.abs(new - old).mean() < FADE_CHANGE:
            return False
        change, half = new - old, middle - old
        size = (change * change).sum()
        share = (half * change).sum() / size
        if abs(share - 0.5) > 0.2 or ((half - share * change) ** 2).sum() > FADE_LEFT * size:
            return False
        return self._align(sharp[0], sharp[2]) < CUT_ALIGN

    def _align(self, a: np.ndarray, b: np.ndarray) -> float:
        # copies, as OpenCV 5.0 writes into the pictures it is given
        return cv2.phaseCorrelate(a.copy(), b.copy(), self.window)[1]

    def _jumps(self, last: np.ndarray) -> bool:
        change, shaking = np.abs(self.last - last).mean(), max(self.shaking)
        self.shaking.append(0.0)
        if change < CUT_CHANGE / CUT_JUMP:  # too little to matter, now or for the next frames
            return False
        align = self._align(last, self.last)
        if align < PAN_ALIGN:
            self.shaking[-1] = change
        if align >= CUT_ALIGN or change < CUT_CHANGE:
            return False
        return change > CUT_JUMP * shaking or _other_colours(self.before[-2][1], self.before[-1][1]) > CUT_COLOURS


def _colours(image: np.ndarray) -> np.ndarray:
    """How much of each of 512 colours is in the picture. Shaking hardly changes that, another shot does."""
    b, g, r = (cv2.resize(image, (48, 27), interpolation=cv2.INTER_AREA) >> 5).reshape(-1, 3).T.astype(int)
    return np.bincount(b * 64 + g * 8 + r, minlength=512) / len(b)


def _other_colours(a: np.ndarray, b: np.ndarray) -> float:
    return np.abs(a - b).sum() / 2

def shirt_colours(image: np.ndarray, box: np.ndarray, grass: np.ndarray) -> np.ndarray:
    """Median Lab colour of the upper body without anything green, the same without grass only, and how much other
    green there is: seven numbers. `grass` is what grass_at_feet says."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = image[max(0, int(y1 + 0.15 * h)) : int(y1 + 0.5 * h), max(0, int(x1 + 0.2 * w)) : int(x1 + 0.8 * w)]
    if crop.shape[0] * crop.shape[1] < SHIRT_MIN_PIXELS:
        return np.full(7, np.nan)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    green = (hsv[:, 0] > 32) & (hsv[:, 0] < 88) & (hsv[:, 1] > 60)
    like_grass = green & (np.isnan(grass[0]) | (np.linalg.norm(lab[:, 1:] - grass[1:], axis=1) < GRASS_LIKE))
    # when nearly all is left out, use the whole crop
    colours = [np.median(lab if out.mean() >= 0.75 else lab[~out], axis=0) for out in (green, like_grass)]
    return np.concatenate([*colours, [green.mean() - like_grass.mean()]])


def pick_shirts(both: np.ndarray) -> np.ndarray:
    """One Lab colour per box from the rows of shirt_colours. Green only counts in a video with a team in green:
    elsewhere it is mostly grass in the shade, and makes the colours less sure."""
    other_green = both[~np.isnan(both[:, 6]), 6]
    green_kit = len(other_green) and (other_green > GREEN_SHIRT).mean() > GREEN_KIT
    return both[:, 3:6] if green_kit else both[:, :3]


def grass_at_feet(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """How bright the grass at someone's feet is (0 to 255), and its Lab a and b. All nan when there is too little of it."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = image[max(0, int(y2 - 0.15 * h)) : int(y2 + 0.15 * h) + 1, max(0, int(x1 - w)) : int(x2 + w) + 1]
    if crop.shape[0] * crop.shape[1] < SHIRT_MIN_PIXELS:
        return np.full(3, np.nan)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] > 25) & (hsv[:, 0] < 95) & (hsv[:, 1] > 40)
    if grass.mean() <= 0.3:
        return np.full(3, np.nan)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.array([np.median(hsv[grass, 2]), *np.median(lab[grass, 1:], axis=0)])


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
        self.is_cut = CutFinder(rate)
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
            enable_cmc=False,  # the ball models need the camera's movement too, so it comes with each frame
        )

    def starts_shot(self, n: int, image: np.ndarray) -> None:
        """Call for every frame, before update. After a cut everyone gets a new track."""
        if self.is_cut(image):
            # nobody can be followed through a cut
            self.cuts.append(n)
            self.first_id = self.next_id
            self._restart()

    def update(self, n: int, image: np.ndarray, found: FrameBoxes) -> None:
        import supervision as sv

        people = sv.Detections(
            xyxy=found.boxes.astype(np.float32), confidence=found.scores.astype(np.float32), class_id=found.roles
        )
        people = self.tracker.update(people, cmc_transform=found.seen.motion[:2])
        keep = people.tracker_id >= 0
        if not keep.any():
            return
        box = people.xyxy[keep]
        track = self.first_id + people.tracker_id[keep]
        self.next_id = max(self.next_id, track.max() + 1)
        grass = [grass_at_feet(image, b) for b in box]
        shirts = np.array([shirt_colours(image, b, g) for b, g in zip(box, grass)], np.float32)
        self.grass += [g[0] for g in grass]
        self.blocks.append((np.full(len(box), n), track, box, people.confidence[keep], people.class_id[keep], shirts))

    def people(self) -> People:
        if not self.blocks:
            none = np.zeros(0, int)
            return People(none, none, np.zeros((0, 4)), np.zeros(0), none, np.zeros((0, 3)))
        people = People(*(np.concatenate(column) for column in zip(*self.blocks)))
        people.shirt = even_light(pick_shirts(people.shirt), np.array(self.grass))
        return people
