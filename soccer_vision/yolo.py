"""Run a YOLO model on pictures that are already on the graphics card."""

import numpy as np
import torch
import torch.nn.functional as F

from .weights import fetch

SIZE = 1280  # the longer side, as the models were trained
STRIDE = 32
GREY = 114 / 255  # what YOLO models are used to seeing around the picture


def upload(images: list[np.ndarray], device: str) -> torch.Tensor:
    """BGR images to one (n, 3, height, width) RGB tensor from 0 to 1; half precision on a graphics card."""
    x = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).flip(1)
    return (x.float() if device == "cpu" else x.half()) / 255


class Yolo:
    def __init__(self, name: str, device: str):
        from ultralytics import YOLO

        model = YOLO(fetch(name))
        self.names = {i: n.lower() for i, n in model.names.items()}
        self.net = model.model.fuse(verbose=False).eval().to(device)
        if device != "cpu":
            self.net.half()

    @torch.inference_mode()
    def __call__(self, pictures: torch.Tensor, least: float) -> list[np.ndarray]:
        """(x1, y1, x2, y2, score, class) rows for each picture, best first."""
        from ultralytics.utils.nms import non_max_suppression

        height, width = pictures.shape[2:]
        scale = SIZE / max(height, width)
        h, w = round(height * scale), round(width * scale)
        if (h, w) != (height, width):
            pictures = F.interpolate(pictures, (h, w), mode="bilinear", align_corners=False)
        down, right = -h % STRIDE, -w % STRIDE
        top, left = round(down / 2 - 0.1), round(right / 2 - 0.1)
        pictures = F.pad(pictures, (left, right - left, top, down - top), value=GREY)
        rows = []
        for found in non_max_suppression(self.net(pictures), least, 0.7, max_det=300, end2end=getattr(self.net, "end2end", False)):
            found = found.float().cpu().numpy()
            found[:, [0, 2]] = ((found[:, [0, 2]] - left) / w * width).clip(0, width)
            found[:, [1, 3]] = ((found[:, [1, 3]] - top) / h * height).clip(0, height)
            rows.append(found)
        return rows
