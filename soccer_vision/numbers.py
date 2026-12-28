"""Read the numbers on the shirts with PARSeq, a reader for any text in pictures."""

from collections.abc import Iterator
from itertools import islice

import cv2
import numpy as np
import torch

from .track import People, rows_by
from .vendor.parseq.model import SIZE, PARSeq
from .video import Clip, ahead, with_progress
from .weights import fetch

EVERY_S = 0.4  # seconds between looks at the same person
LEAST_HIGH = 40  # pixels; the number on a smaller person cannot be read
# top, bottom, left and right of what is cut out, as shares of the person's box. The mean of all four is right more often
LOOKS = ((0.18, 0.48, 0.18, 0.82), (0.15, 0.45, 0.22, 0.78), (0.17, 0.42, 0.28, 0.72), (0.12, 0.40, 0.22, 0.78))
GLANCE = 0.1  # chance of the best number in the first look below which the others are not taken: 57% of all people
LEAST = 0.3  # chance below which a number is not written down
NEVER = 1  # read 717 times in 16 labelled clips and never right: half a number, or a stripe
BATCH = 32  # pictures of the video at a time
AT_ONCE = 256  # cut-outs


class NumberReader:
    def __init__(self, device: str):
        self.device = device
        self.net = PARSeq()
        self.net.load_state_dict(torch.load(fetch("shirt-numbers"), map_location="cpu", weights_only=True))
        self.net.to(device).eval()

    @torch.inference_mode()
    def __call__(self, looks: np.ndarray) -> np.ndarray:
        """Chance of each number from 0 to 99 (0 is never read). `looks` has all cut-outs of some people: (n, 4, height, width, 3)."""
        chance = self._chances(looks[:, 0])
        again = chance.max(1) > GLANCE
        for k in range(1, len(LOOKS)):
            chance[again] += self._chances(looks[again, k])
        chance[again] /= len(LOOKS)
        chance[~again] = 0
        return chance

    def _chances(self, crops: np.ndarray) -> np.ndarray:
        if len(crops) > AT_ONCE:
            return np.concatenate([self._chances(crops[i : i + AT_ONCE]) for i in range(0, len(crops), AT_ONCE)])
        if not len(crops):
            return np.zeros((0, 100))
        x = torch.from_numpy(crops).to(self.device).permute(0, 3, 1, 2)
        with torch.autocast("cuda", enabled=self.device.startswith("cuda")):
            scores = self.net(x.float() / 127.5 - 1, 2)
        return number_chances(scores.float().softmax(-1)[..., :11].cpu().numpy())


def number_chances(characters: np.ndarray) -> np.ndarray:
    """From the chance of the end and of each digit, at three places, to that of each number from 1 to 99."""
    end, digit = characters[..., 0], characters[..., 1:]
    chance = (digit[:, 0, :, None] * digit[:, 1, None, :] * end[:, 2, None, None]).reshape(-1, 100)
    chance[:, :10] = digit[:, 0] * end[:, 1, None]  # no number starts with 0
    chance[:, 0] = 0
    return chance


def cut_out(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """All looks at the shirt of one person."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    looks = np.zeros((len(LOOKS), *SIZE, 3), np.uint8)
    for look, (top, bottom, left, right) in zip(looks, LOOKS):
        crop = image[max(0, int(y1 + top * h)) : int(y1 + bottom * h), max(0, int(x1 + left * w)) : int(x1 + right * w)]
        if crop.size:
            look[:] = cv2.cvtColor(cv2.resize(crop, SIZE[::-1], interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    return looks


def read_numbers(clip: Clip, people: People, reader: NumberReader) -> np.ndarray:
    """Per row of people the number read on the shirt and its chance, both 0 where none was."""
    read = np.zeros((len(people), 2))
    rows_at = rows_by(people.frame)
    high = people.box[:, 3] - people.box[:, 1] >= LEAST_HIGH

    def seen() -> Iterator:
        for n, image in clip.frames(max(1, round(EVERY_S * clip.rate))):
            rows = rows_at.get(n, np.zeros(0, int))
            rows = rows[high[rows]]
            yield n, rows, np.array([cut_out(image, box) for box in people.box[rows]], np.uint8).reshape(-1, len(LOOKS), *SIZE, 3)

    pictures = with_progress(ahead(seen()), clip)
    while batch := list(islice(pictures, BATCH)):
        rows = np.concatenate([rows for _, rows, _ in batch])
        chance = reader(np.concatenate([looks for *_, looks in batch]))
        best = chance.argmax(1)
        sure = chance[np.arange(len(rows)), best]
        read[rows] = np.column_stack([best, sure]) * ((sure > LEAST) & (best != NEVER))[:, None]
    return read
