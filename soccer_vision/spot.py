"""Find events in the video with two ready-made T-DEED networks."""

import importlib.util
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .vendor.tdeed.model import TDEED
from .video import Clip
from .weights import fetch

BALL_ACTIONS = "pass|drive|header|high pass|out|cross|throw-in|shot|block|tackle|free kick|goal".split("|")
MATCH_EVENTS = (
    "penalty|kick-off|goal|substitution|offside|shot on target|shot off target|clearance|ball out of play|throw-in|foul"
    "|indirect free kick|direct free kick|corner|yellow card|red card|second yellow card"
).split("|")
SIZE = (796, 448)
LENGTH = 100  # frames the networks look at together
PAD = 5  # black frames before the first one


@dataclass(frozen=True)
class Model:
    weight: str
    labels: list[str]
    heads: tuple[int, ...]
    layers: int
    kernel: int
    rate: float  # frames per second the network was trained on
    hop: int  # frames between windows
    window: int  # frames within which two hits of one label count as the same event


MODELS = {
    "ball-actions": Model("ball-actions", BALL_ACTIONS, (13, 18), 2, 9, 12.5, 25, 12),
    "match-events": Model("match-events", MATCH_EVENTS, (18,), 3, 11, 25 / 12, 50, 6),
}


@dataclass(frozen=True)
class Hit:
    time: float  # seconds from the start of the file
    label: str
    score: float
    model: str


def _gate_shift():
    spec = importlib.util.spec_from_file_location("tdeed_gsf", fetch("gate-shift"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._GSF


class Spotter:
    def __init__(self, name: str, device: str):
        self.name, self.model, self.device = name, MODELS[name], device
        m = self.model
        self.net = TDEED(_gate_shift(), list(m.heads), LENGTH, m.layers, m.kernel)
        self.net.load_state_dict(torch.load(fetch(m.weight), map_location="cpu", weights_only=True))
        self.net.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    def __call__(self, clip: Clip, floor: float = 0.1) -> list[Hit]:
        """Every hit scoring at least `floor`, in time order."""
        rate, labels = self.model.rate, self.model.labels
        total = max(1, int((clip.stop - clip.start) / clip.fps * rate))
        scores = np.zeros((total, len(labels) + 1))
        seen = np.zeros(total)
        for start, images in self._windows(clip, total):
            found = self._run(images)
            lo, hi = max(0, start), min(total, start + LENGTH)
            scores[lo:hi] += found[lo - start : hi - start]
            seen[lo:hi] += 1
        scores /= np.maximum(seen, 1)[:, None]
        hits = [
            Hit(clip.start / clip.fps + i / rate, label, score, self.name)
            for c, label in enumerate(labels, 1)
            for i, score in peaks(scores[:, c], self.model.window, floor)
        ]
        return sorted(hits, key=lambda h: h.time)

    def _windows(self, clip: Clip, total: int):
        """Overlapping windows of small frames. The last one ends with the clip."""
        black = torch.zeros((3, SIZE[1], SIZE[0]), dtype=torch.uint8)
        # the networks were trained with at most a few black frames before the video starts
        window, start = deque([black] * PAD, maxlen=LENGTH), -PAD
        since = self.model.hop
        for image in self._images(clip, total):
            if len(window) == LENGTH:
                start += 1
            window.append(image)
            since += 1
            if len(window) == LENGTH and since >= self.model.hop:
                yield start, torch.stack(list(window))
                since = 0
        if since:
            # a clip shorter than one window is filled up with its last frame
            images = list(window) + [window[-1]] * (LENGTH - len(window))
            yield start, torch.stack(images)

    def _images(self, clip: Clip, total: int):
        """Frames at the network's own rate, whatever the rate of the video."""
        wanted = 0
        for n, image in clip.frames():
            while wanted < total and n - clip.start >= wanted * clip.fps / self.model.rate - clip.step / 2:
                small = cv2.cvtColor(cv2.resize(image, SIZE), cv2.COLOR_BGR2RGB)
                yield torch.from_numpy(small).permute(2, 0, 1)
                wanted += 1

    @torch.inference_mode()
    def _run(self, images: torch.Tensor) -> np.ndarray:
        x = (images.to(self.device).float() / 255 - self.mean) / self.std
        with torch.autocast("cuda", enabled=self.device != "cpu"):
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
