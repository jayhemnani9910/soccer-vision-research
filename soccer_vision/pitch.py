"""Where on the pitch things are: a camera fit from the pitch markings.

Positions are metres from the centre spot: x runs along the pitch (-52.5 to 52.5, left goal to
right goal as seen on screen), y across it (-34 is the far touchline, 34 the near one).
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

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

LENGTH, WIDTH = 105.0, 68.0  # the fit assumes a pitch of this size
EVERY_S = 0.4  # seconds between fits; frames in between are interpolated
MAX_GAP_S = 1.3  # never interpolate over a longer hole than this
MAX_ERROR_PX = 8.0  # how far the fitted markings may be from the seen ones, on a 1920 wide frame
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


@dataclass
class Fit:
    matrix: np.ndarray  # 3x3, pitch metres to pixels
    camera: np.ndarray  # where the camera stands, metres
    error: float  # pixels between fitted and seen markings


class PitchFinder:
    def __init__(self, device: str):
        self.device = device
        self.points = _load("pitch-points", 58, True, device)
        self.lines = _load("pitch-lines", 24, False, device)

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> Fit | None:
        """The camera fit, or None when the markings do not fix the camera."""
        rgb = cv2.cvtColor(cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
        with torch.autocast("cuda", enabled=self.device != "cpu"):
            points, lines = self.points(x), self.lines(x)
        points = get_keypoints_from_heatmap_batch_maxpool(points[:, :-1].float())
        lines = get_keypoints_from_heatmap_batch_maxpool_l(lines[:, :-1].float())
        points, lines = coords_to_dict(points, KEYPOINT_MIN), coords_to_dict(lines, LINE_MIN)
        points, lines = complete_keypoints(points[0], lines[0], w=960, h=540, normalize=True)
        height, width = image.shape[:2]
        fit = FramebyFrameCalib(iwidth=width, iheight=height, denormalize=True)
        fit.update(points, lines)
        found = fit.heuristic_voting(refine_lines=True)
        if found is None or not found["rep_err"] <= MAX_ERROR_PX * width / 1920:
            return None
        matrix = _ground_matrix(found["cam_params"])
        if matrix is None:
            return None
        return Fit(matrix, np.array(found["cam_params"]["position_meters"]), float(found["rep_err"]))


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
    fits = {n: finder(image) for n, image in with_progress(ahead(clip.frames(every)), clip)}
    return {n: f for n, f in fits.items() if f is not None}


def fill_between(fits: dict[int, Fit], clip: Clip, cuts: list[int]) -> dict[int, np.ndarray]:
    """A matrix for every frame that lies close to good fits in the same shot."""
    full = {n: f.matrix for n, f in fits.items()}
    known = sorted(fits)
    for a, b in zip(known, known[1:]):
        if (b - a) / clip.fps > MAX_GAP_S or any(a < c <= b for c in cuts):
            continue
        for n in range(a + clip.step, b, clip.step):
            t = (n - a) / (b - a)
            # the matrices are in metres and pixels, so a slow camera move is close to linear
            full[n] = (1 - t) * fits[a].matrix + t * fits[b].matrix
    return full


def to_pitch(matrix: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Pixels on the ground to pitch metres; nan for pixels above the horizon."""
    points = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(matrix).T
    with np.errstate(divide="ignore", invalid="ignore"):
        metres = points[:, :2] / points[:, 2:]
    ahead = points[:, 2] > 0
    return np.where(ahead[:, None], metres, np.nan)
