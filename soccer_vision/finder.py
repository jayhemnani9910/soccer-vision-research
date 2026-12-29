"""Two more ball models beside the detector: one for tiny balls, and one that looks at three frames at once."""

import numpy as np
import torch
import torch.nn.functional as F

from .pick import Seen, merge
from .vendor.wasb.model import FRAMES, BallNet
from .weights import fetch
from .yolo import Yolo, compiled

SURE = 0.6  # with the detector this sure of the ball in all pictures, the others add nothing
FEW_PEOPLE = 4  # with fewer in view it is a close-up: a third of a whole match, and no events are told there
SMALL_MIN = 0.02  # weak candidates are welcome: pick.py weighs them all
HEAT_MIN = 0.05
TILES, OVERLAP = 2, 0.15  # the three-frame model sees 512x288 pixels, so it gets the picture in 2x2 parts
NET_SIZE = (512, 288)
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

MODELS = ("small-ball", "ball-heatmap")


class BallFinder:
    def __init__(self, device: str, without: tuple[str, ...] = (), fast: bool = False):
        """`without` names the models that could not be downloaded. The others then have to do."""
        self.device = device
        self.small = None if "small-ball" in without else Yolo("small-ball", device, fast)
        self.net = None if "ball-heatmap" in without else self._load_net()
        if self.net is not None and fast:
            self.net = compiled(self.net)

    def _load_net(self) -> BallNet:
        net = BallNet()
        state = torch.load(fetch("ball-heatmap"), map_location="cpu", weights_only=True)["model_state_dict"]
        net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        net.to(self.device, memory_format=torch.channels_last).eval()
        return net if self.device == "cpu" else net.half()

    def __call__(self, pictures: torch.Tensor, moves: list[np.ndarray], balls: list[np.ndarray], people: list[np.ndarray]) -> list[Seen]:
        """`pictures` are up to three frames in a row, `moves` how the camera moved, `balls` and `people` what the detector found."""
        width = pictures.shape[3]
        nothing = [np.zeros((0, 3))] * len(pictures)
        unsure = min(ball[:, 2].max(initial=0) for ball in balls) < SURE
        look = unsure and max(len(boxes) for boxes in people) >= FEW_PEOPLE
        small = self._small(pictures) if self.small and look else nothing
        heat = self._heat(pictures, moves) if self.net is not None and look else nothing
        return [
            Seen(merge([ball, s, h], width / 1920), box, move) for ball, s, h, box, move in zip(balls, small, heat, people, moves)
        ]

    def _small(self, pictures: torch.Tensor) -> list[np.ndarray]:
        return [np.column_stack([(rows[:, :2] + rows[:, 2:4]) / 2, rows[:, 4]]) for rows in self.small(pictures, SMALL_MIN)]

    @torch.inference_mode()
    def _heat(self, pictures: torch.Tensor, moves: list[np.ndarray]) -> list[np.ndarray]:
        count, _, height, width = pictures.shape
        # the model learned from cameras that stand still, so all three are laid over the middle one
        three = [min(i, count - 1) for i in range(FRAMES)]
        over = [np.linalg.inv(moves[1]) if count > 1 else np.eye(3), np.eye(3), moves[2] if count > 2 else np.eye(3)]
        x = pictures[three].float()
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
        for i in range(count):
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
