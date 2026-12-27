"""Run a YOLO model on pictures that are already on the graphics card."""

import os

import numpy as np
import torch
import torch.nn.functional as F

from .detect import BATCH
from .weights import fetch

SIZE = 1280  # the longer side, as the models were trained
STRIDE = 32
GREY = 114 / 255  # what YOLO models are used to seeing around the picture


def upload(images: list[np.ndarray], device: str) -> torch.Tensor:
    """BGR images to one (n, 3, height, width) RGB tensor from 0 to 1; half precision on a graphics card."""
    x = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).flip(1)
    return (x.float() if device == "cpu" else x.half()) / 255


def compiled(net: torch.nn.Module):
    """The same network, a third faster, after a minute of work at its first picture. Its input must keep one size."""
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")  # each helper takes half a GB of memory
    fast = None

    def run(x: torch.Tensor):
        nonlocal fast
        if fast is None:
            net(x)  # YOLO lays out its grid at the first picture; that part cannot be compiled
            fast = torch.compile(net, dynamic=False)
        try:
            return fast(x)
        except Exception as e:
            if fast is net:
                raise
            # it needs a C++ compiler, which not every computer has
            print(f"  going on without compiled networks, a bit slower ({type(e).__name__})", flush=True)
            fast = net
            return net(x)

    return run


class Yolo:
    def __init__(self, name: str, device: str, fast: bool = False):
        """`fast` compiles the network, which only pays in a long video."""
        from ultralytics import YOLO

        model = YOLO(fetch(name))
        self.names = {i: n.lower() for i, n in model.names.items()}
        net = model.model.fuse(verbose=False).eval().to(device, memory_format=torch.channels_last)
        self.end2end = getattr(net, "end2end", False)
        self.net = net if device == "cpu" else net.half()
        self.fast = fast
        if fast:
            self.net = compiled(self.net)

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
        count = len(pictures)
        if self.fast and count < BATCH:
            pictures = torch.cat([pictures, pictures[-1:].expand(BATCH - count, -1, -1, -1)])
        pictures = pictures.contiguous(memory_format=torch.channels_last)
        rows = []
        for found in non_max_suppression(self.net(pictures), least, 0.7, max_det=300, end2end=self.end2end)[:count]:
            found = found.float().cpu().numpy()
            found[:, [0, 2]] = ((found[:, [0, 2]] - left) / w * width).clip(0, width)
            found[:, [1, 3]] = ((found[:, [1, 3]] - top) / h * height).clip(0, height)
            rows.append(found)
        return rows
