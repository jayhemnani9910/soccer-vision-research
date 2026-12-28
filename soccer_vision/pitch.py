"""Fit a camera to the pitch markings with PnLCalib."""

from itertools import islice

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .ground import LENGTH, WIDTH, Fit
from .vendor.pnlcalib.calib import FramebyFrameCalib
from .vendor.pnlcalib.heatmap import (
    complete_keypoints,
    coords_to_dict,
    get_keypoints_from_heatmap_batch_maxpool,
    get_keypoints_from_heatmap_batch_maxpool_l,
)
from .vendor.pnlcalib.hrnet import HighResolutionNet
from .video import Clip, ahead, with_progress
from .weights import fetch

EVERY_S = 0.8  # seconds between fits; in between, the last fit moves with the camera
MAX_ERROR_PX = 8.0  # how far the fitted markings may be from the seen ones, on a 1920 wide frame
BATCH = 4
HEAT_SCALE = 2  # the heatmaps are half the size of the picture
SPOT = 3  # pixels around a peak that belong to it
KEYPOINT_MIN, LINE_MIN = 0.3434, 0.7867  # PnLCalib's own thresholds


def _config(outputs: int) -> dict:
    def stage(modules, channels, block="BASIC"):
        return {
            "NUM_MODULES": modules,
            "NUM_BRANCHES": len(channels),
            "BLOCK": block,
            "NUM_BLOCKS": [4] * len(channels),
            "NUM_CHANNELS": channels,
            "FUSE_METHOD": "SUM",
        }

    extra = {
        "FINAL_CONV_KERNEL": 1,
        "STAGE1": stage(1, [64], "BOTTLENECK"),
        "STAGE2": stage(1, [48, 96]),
        "STAGE3": stage(4, [48, 96, 192]),
        "STAGE4": stage(3, [48, 96, 192, 384]),
    }
    return {"MODEL": {"NUM_JOINTS": outputs, "EXTRA": extra}}


def _load(name: str, outputs: int, keypoints: bool, device: str) -> torch.nn.Module:
    net = HighResolutionNet(_config(outputs), keypoints=keypoints)
    net.load_state_dict(torch.load(fetch(name), map_location="cpu", weights_only=True))
    return net.to(device).eval()


class PitchFinder:
    def __init__(self, device: str, fast: bool = False):
        """`fast` compiles the networks, which only pays in a long video."""
        self.device, self.fast = device, fast
        self.points = _load("pitch-points", 58, True, device)
        self.lines = _load("pitch-lines", 24, False, device)
        if fast:
            from .yolo import compiled

            self.points, self.lines = compiled(self.points), compiled(self.lines)

    @torch.inference_mode()
    def markings(self, images: list[np.ndarray]) -> list[tuple[dict, dict]]:
        """The points and lines of the pitch seen in each picture, from 0 to 1."""
        small = [cv2.cvtColor(cv2.resize(i, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for i in images]
        x = torch.from_numpy(np.stack(small)).to(self.device).permute(0, 3, 1, 2)
        if self.fast and len(x) < BATCH:
            x = torch.cat([x, x[-1:].expand(BATCH - len(x), -1, -1, -1)])
        with torch.autocast("cuda", enabled=self.device.startswith("cuda")):
            points, lines = self.points(x.float() / 255), self.lines(x.float() / 255)
        points, lines = points[: len(images), :-1].float(), lines[: len(images), :-1].float()
        points = _centre(points, get_keypoints_from_heatmap_batch_maxpool(points))
        lines = _centre(lines, get_keypoints_from_heatmap_batch_maxpool_l(lines))
        points, lines = coords_to_dict(points, KEYPOINT_MIN), coords_to_dict(lines, LINE_MIN)
        return [complete_keypoints(p, q, w=960, h=540, normalize=True) for p, q in zip(points, lines)]

    @staticmethod
    def fit(points: dict, lines: dict, width: int, height: int) -> Fit | None:
        """The camera fit, or None when the markings do not fix the camera."""
        fit = FramebyFrameCalib(iwidth=width, iheight=height, denormalize=True)
        fit.update(points, lines)
        try:
            found = fit.heuristic_voting(refine_lines=True)
        except cv2.error:  # points that lie so that they fix nothing
            return None
        if found is None or not found["rep_err"] <= MAX_ERROR_PX * width / 1920:
            return None
        matrix = _ground_matrix(found["cam_params"])
        if matrix is None:
            return None
        return Fit(matrix, np.array(found["cam_params"]["position_meters"]), float(found["rep_err"]))


def _centre(heat: torch.Tensor, peaks: torch.Tensor) -> torch.Tensor:
    """Move each peak to the middle of the bright spot around it. The highest pixel alone is partly luck:
    in half precision its neighbours are often just as high. This brought people from 0.50 to 0.41 m off."""
    n, c, k, _ = peaks.shape
    size = 2 * SPOT + 1
    x, y = (peaks[..., i].to(heat.device) / HEAT_SCALE for i in (0, 1))
    around = torch.arange(-SPOT, SPOT + 1, device=heat.device)
    padded = F.pad(heat, (SPOT,) * 4)
    rows = (y.long()[..., None, None] + SPOT + around[:, None]).expand(n, c, k, size, size)
    columns = (x.long()[..., None, None] + SPOT + around).expand(n, c, k, size, size)
    spot = padded.flatten(2).gather(2, (rows * padded.shape[-1] + columns).flatten(2)).view(n, c, k, size, size)
    total = spot.sum((-1, -2)).clamp_min(1e-6)
    peaks = peaks.clone()
    peaks[..., 0] += HEAT_SCALE * ((spot * around).sum((-1, -2)) / total).to(peaks.device)
    peaks[..., 1] += HEAT_SCALE * ((spot * around[:, None]).sum((-1, -2)) / total).to(peaks.device)
    return peaks


def _ground_matrix(camera: dict) -> np.ndarray | None:
    x, y, z = camera["position_meters"]
    # match cameras stand beside or behind the pitch, and above it (z points down)
    if not (3 < -z < 80 and abs(x) < 120 and abs(y) < 160 and (abs(y) > WIDTH / 2 or abs(x) > LENGTH / 2)):
        return None
    cx, cy = camera["principal_point"]
    k = np.array([[camera["x_focal_length"], 0, cx], [0, camera["y_focal_length"], cy], [0, 0, 1]])
    pose = np.column_stack([np.eye(3), [-x, -y, -z]])
    matrix = k @ np.array(camera["rotation_matrix"]) @ pose
    return matrix[:, [0, 1, 3]]


def find_pitch(clip: Clip, finder: PitchFinder) -> dict[int, Fit]:
    """Camera fits for every few frames; frames without a good fit are left out."""
    every = max(1, round(EVERY_S * clip.rate))

    def seen():
        frames = ahead(clip.frames(every))
        while batch := list(islice(frames, BATCH)):
            yield from zip([n for n, _ in batch], finder.markings([image for _, image in batch]))

    # the models and the maths overlap: one needs the graphics card, the other the processor
    fits = {n: finder.fit(*found, clip.width, clip.height) for n, found in with_progress(ahead(seen()), clip)}
    return {n: f for n, f in fits.items() if f is not None}
