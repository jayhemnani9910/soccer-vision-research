"""Two more ball models beside the detector: one for tiny balls, and one that looks at three frames at once."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .pick import Seen, merge
from .vendor.wasb.model import FRAMES, BallNet
from .weights import fetch

IMAGE_SIZE = 1280
SMALL_MIN = 0.02  # weak candidates are welcome: pick.py weighs them all
HEAT_MIN = 0.05
TILES, OVERLAP = 2, 0.15  # the three-frame model sees 512x288 pixels, so it gets the picture in 2x2 parts
NET_SIZE = (512, 288)
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
GREY = (640, 360)  # enough to see how the camera moves


MODELS = ("small-ball", "ball-heatmap")


class BallFinder:
    def __init__(self, device: str, without: tuple[str, ...] = ()):
        """`without` names the models that could not be downloaded. The others then have to do."""
        from ultralytics import YOLO

        self.device = device
        self.last = None
        self.small = None if "small-ball" in without else YOLO(fetch("small-ball"))
        self.net = None if "ball-heatmap" in without else self._load_net()

    def _load_net(self) -> BallNet:
        net = BallNet()
        state = torch.load(fetch("ball-heatmap"), map_location="cpu", weights_only=True)["model_state_dict"]
        net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        net.to(self.device, memory_format=torch.channels_last).eval()
        return net if self.device == "cpu" else net.half()

    def __call__(self, images: list[np.ndarray], balls: list[np.ndarray], people: list[np.ndarray]) -> list[Seen]:
        """`images` are up to three frames in a row, `balls` and `people` what the detector found in them."""
        grey = [cv2.cvtColor(cv2.resize(i, GREY, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for i in images]
        height, width = images[0].shape[:2]
        size = np.diag([width / GREY[0], height / GREY[1], 1])
        moves = [size @ _motion(a, b) @ np.linalg.inv(size) for a, b in zip([self.last, *grey], grey)]
        self.last = grey[-1]
        nothing = [np.zeros((0, 3))] * len(images)
        small = self._small(images) if self.small else nothing
        heat = self._heat(images, moves) if self.net else nothing
        return [
            Seen(merge([ball, s, h], width / 1920), box, move) for ball, s, h, box, move in zip(balls, small, heat, people, moves)
        ]

    def _small(self, images: list[np.ndarray]) -> list[np.ndarray]:
        found = self.small.predict(
            images, imgsz=IMAGE_SIZE, conf=SMALL_MIN, device=self.device, quantize=None if self.device == "cpu" else 16, verbose=False
        )
        boxes = [(r.boxes.xywh.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in found]
        return [np.column_stack([xywh[:, :2], score]) for xywh, score in boxes]

    @torch.inference_mode()
    def _heat(self, images: list[np.ndarray], moves: list[np.ndarray]) -> list[np.ndarray]:
        height, width = images[0].shape[:2]
        # the model learned from cameras that stand still, so all three are laid over the middle one
        three = [min(i, len(images) - 1) for i in range(FRAMES)]
        over = [np.linalg.inv(moves[1]) if len(images) > 1 else np.eye(3), np.eye(3), moves[2] if len(images) > 2 else np.eye(3)]
        x = torch.from_numpy(np.stack([images[i] for i in three])).to(self.device).permute(0, 3, 1, 2).flip(1).float() / 255
        x = (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(SPREAD).view(1, 3, 1, 1)
        w, h = width / (TILES - (TILES - 1) * OVERLAP), height / (TILES - (TILES - 1) * OVERLAP)
        corners = np.array([(a, b) for a in np.linspace(0, width - w, TILES) for b in np.linspace(0, height - h, TILES)])
        parts = []
        for left, top in corners:
            place = np.array([[w / NET_SIZE[0], 0, left], [0, h / NET_SIZE[1], top], [0, 0, 1]])
            parts.append(F.grid_sample(x, self._grid([m @ place for m in over], width, height), align_corners=False).flatten(0, 1))
        parts = torch.stack(parts).to(memory_format=torch.channels_last)
        heat = self.net(parts if self.device == "cpu" else parts.half()).float().sigmoid()
        tile, frame, row, column = ((heat == F.max_pool2d(heat, 7, 1, 3)) & (heat > HEAT_MIN)).nonzero(as_tuple=True)
        score = heat[tile, frame, row, column].cpu().numpy()
        tile, frame, row, column = (t.cpu().numpy() for t in (tile, frame, row, column))
        at = np.column_stack([(column + 0.5) * w / NET_SIZE[0], (row + 0.5) * h / NET_SIZE[1]]) + corners[tile]
        found = []
        for i in range(len(images)):
            k = frame == three.index(i)
            xy = np.column_stack([at[k], np.ones(k.sum())]) @ over[three.index(i)][:2].T
            found.append(np.column_stack([xy, score[k]]))
        return found

    def _grid(self, moves: list[np.ndarray], width: int, height: int) -> torch.Tensor:
        """Where to take each pixel of the net's picture from, in the -1 to 1 that grid_sample wants."""
        to_unit = np.array([[2 / width, 0, -1], [0, 2 / height, -1], [0, 0, 1]])
        u = torch.arange(NET_SIZE[0], device=self.device) + 0.5
        v = torch.arange(NET_SIZE[1], device=self.device) + 0.5
        x, y = torch.meshgrid(u, v, indexing="xy")
        at = torch.stack([x, y, torch.ones_like(x)], -1)
        return torch.stack([at @ at.new_tensor((to_unit @ m)[:2]).T for m in moves])


def _motion(a: np.ndarray | None, b: np.ndarray) -> np.ndarray:
    """3x3 matrix from a pixel of picture a to the same thing in picture b."""
    still = np.eye(3)
    corners = None if a is None else cv2.goodFeaturesToTrack(a, 300, 0.01, 8)
    if corners is None:
        return still
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None)
    ok = ok.ravel() == 1
    move = cv2.estimateAffinePartial2D(corners[ok], moved[ok])[0] if ok.sum() >= 6 else None
    # a matrix that squeezes the picture flat cannot be turned round
    return still if move is None or np.linalg.det(move[:, :2]) < 0.1 else np.vstack([move, [0, 0, 1]])
