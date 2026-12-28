"""Find passes, shots and other ball actions with a ready-made T-DEED network."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .vendor.tdeed.model import TDEED
from .video import Clip, ahead, with_progress
from .weights import fetch

LABELS = "pass|drive|header|high pass|out|cross|throw-in|shot|block|tackle|free kick|goal".split("|")
SIZE = (796, 448)
LENGTH = 100  # frames the network looks at together
PAD = 5  # black frames before the first one
RATE = 12.5  # frames per second the network was trained on
HOP = 25  # frames between windows
QUICK_HOP = 50  # found 37 passes where 25 found 39
SAME = 12  # frames within which two hits of one label count as the same event


@dataclass(frozen=True)
class Hit:
    time: float  # seconds from the start of the file
    label: str
    score: float


def _gate_shift():
    # not imported: that would run a cached copy next to the file, which nobody checked
    path, names = fetch("gate-shift"), {"__name__": "tdeed_gsf"}
    exec(compile(path.read_bytes(), str(path), "exec"), names)
    return names["_GSF"]


class Spotter:
    def __init__(self, device: str, hop: int = HOP, fast: bool = False):
        """`fast` compiles the network, which only pays in a long video."""
        self.device, self.hop = device, hop
        # the second head was for the authors' extra training data
        self.net = TDEED(_gate_shift(), [len(LABELS) + 1, 18], LENGTH)
        self.net.load_state_dict(torch.load(fetch("ball-actions"), map_location="cpu", weights_only=True))
        self.net.to(device).eval()
        if fast:
            from .yolo import compiled

            self.net = compiled(self.net)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    def __call__(self, clip: Clip, floor: float = 0.1) -> list[Hit]:
        """Every hit scoring at least `floor`, in time order."""
        total = max(1, int((clip.stop - clip.start) / clip.fps * RATE))
        scores = np.zeros((total, len(LABELS) + 1))
        seen = np.zeros(total)
        for start, images in ahead(self._windows(clip, total), 2):
            found = self._run(images)
            lo, hi = max(0, start), min(total, start + LENGTH)
            scores[lo:hi] += found[lo - start : hi - start]
            seen[lo:hi] += 1
        scores /= np.maximum(seen, 1)[:, None]
        hits = [
            Hit(clip.start / clip.fps + i / RATE, label, score)
            for c, label in enumerate(LABELS, 1)
            for i, score in peaks(scores[:, c], SAME, floor)
        ]
        return sorted(hits, key=lambda h: h.time)

    def _windows(self, clip: Clip, total: int):
        """Overlapping windows of small frames. The last one ends with the clip."""
        black = torch.zeros((SIZE[1], SIZE[0], 3), dtype=torch.uint8)
        # the network was trained with at most a few black frames before the video starts
        window, start = deque([black] * PAD, maxlen=LENGTH), -PAD
        since = self.hop
        for image in self._images(clip, total):
            if len(window) == LENGTH:
                start += 1
            window.append(image)
            since += 1
            if len(window) == LENGTH and since >= self.hop:
                yield start, torch.stack(list(window))
                since = 0
        if since:
            # a clip shorter than one window is filled up with its last frame
            images = list(window) + [window[-1]] * (LENGTH - len(window))
            yield start, torch.stack(images)

    def _images(self, clip: Clip, total: int):
        """Frames at the network's own rate, whatever the rate of the video."""
        wanted = 0
        every = int(clip.rate / RATE) if clip.rate % RATE == 0 else 1
        for n, image in with_progress(ahead(clip.frames(every)), clip):
            while wanted < total and n - clip.start >= wanted * clip.fps / RATE - clip.step / 2:
                small = cv2.cvtColor(cv2.resize(image, SIZE), cv2.COLOR_BGR2RGB)
                yield torch.from_numpy(small)
                wanted += 1

    @torch.inference_mode()
    def _run(self, images: torch.Tensor) -> np.ndarray:
        x = (images.to(self.device).permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        with torch.autocast("cuda", enabled=self.device.startswith("cuda")):
            classes, offsets = self.net(x[None])
        classes = classes[0].float().softmax(-1).cpu().numpy()
        # each frame points at the moment of the event it sees
        target = np.clip(np.arange(LENGTH) - offsets[0].float().round().int().cpu().numpy(), 0, LENGTH - 1)
        moved = np.zeros_like(classes)
        np.maximum.at(moved, target, classes)
        return moved


def peaks(scores: np.ndarray, window: int, floor: float) -> list[tuple[int, float]]:
    """Highest scores first; scores close to a taken one are faded, as in T-DEED."""
    scores = scores.copy()
    taken = []
    while scores[i := int(scores.argmax())] >= floor:
        taken.append((i, float(scores[i])))
        near = np.arange(max(0, i - window), min(len(scores), i + window + 1))
        scores[near] *= ((near - i) / window) ** 2
    return taken
