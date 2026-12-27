"""The WASB ball network, for inference only. From https://github.com/nttcom/WASB-SBDT, commit 923462cacdeb.

SPDX-License-Identifier: MIT. Copyright (c) 2023 NTT Communications Corporation (see LICENSE).
An HRNet, adapted by its authors from https://github.com/HRNet, copyright (c) Microsoft, MIT License.
Written shorter here; the layers and their names are the same, so the published weights fit.
"""

import torch
from torch import nn

FRAMES = 3  # it looks at three frames at once, and gives a heatmap for each


def _conv(inputs: int, outputs: int, size: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, size, stride, size // 2, bias=False), nn.BatchNorm2d(outputs))


class _Bottleneck(nn.Module):
    def __init__(self, inputs: int, planes: int):
        super().__init__()
        self.conv1, self.bn1 = _conv(inputs, planes, 1)
        self.conv2, self.bn2 = _conv(planes, planes, 3)
        self.conv3, self.bn3 = _conv(planes, 4 * planes, 1)
        self.downsample = _conv(inputs, 4 * planes, 1)

    def forward(self, x):
        y = self.bn1(self.conv1(x)).relu()
        y = self.bn2(self.conv2(y)).relu()
        return (self.bn3(self.conv3(y)) + self.downsample(x)).relu()


class _Block(nn.Module):
    def __init__(self, planes: int):
        super().__init__()
        self.conv1, self.bn1 = _conv(planes, planes, 3)
        self.conv2, self.bn2 = _conv(planes, planes, 3)

    def forward(self, x):
        y = self.bn1(self.conv1(x)).relu()
        return (self.bn2(self.conv2(y)) + x).relu()


class _Stage(nn.Module):
    """Pictures at several sizes, each refined and then mixed with all the others."""

    def __init__(self, planes: list[int]):
        super().__init__()
        self.branches = nn.ModuleList(nn.Sequential(_Block(p), _Block(p)) for p in planes)
        self.fuse_layers = nn.ModuleList(
            nn.ModuleList(self._mix(planes, i, j) for j in range(len(planes))) for i in range(len(planes))
        )

    @staticmethod
    def _mix(planes: list[int], to: int, source: int) -> nn.Module:
        if source == to:
            return nn.Identity()
        if source > to:
            return nn.Sequential(*_conv(planes[source], planes[to], 1), nn.Upsample(scale_factor=2 ** (source - to)))
        down = [nn.Sequential(*_conv(planes[source], planes[source], 3, 2), nn.ReLU()) for _ in range(to - source - 1)]
        return nn.Sequential(*down, _conv(planes[source], planes[to], 3, 2))

    def forward(self, x):
        x = [branch(part) for branch, part in zip(self.branches, x)]
        return [sum(mix(part) for mix, part in zip(row, x)).relu() for row in self.fuse_layers]


class BallNet(nn.Module):
    """(n, 9, 288, 512) in, three frames of normalised RGB; (n, 3, 288, 512) heatmaps out."""

    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = _conv(3 * FRAMES, 64, 3)
        self.conv2, self.bn2 = _conv(64, 64, 3)
        self.layer1 = nn.Sequential(_Bottleneck(64, 32))
        planes = [16, 32, 64, 128]
        self.transition1 = nn.ModuleList(
            [nn.Sequential(*_conv(128, 16, 3), nn.ReLU()), nn.Sequential(nn.Sequential(*_conv(128, 32, 3, 2), nn.ReLU()))]
        )
        self.stage2 = nn.Sequential(_Stage(planes[:2]))
        self.transition2 = nn.ModuleList(
            [nn.Identity(), nn.Identity(), nn.Sequential(nn.Sequential(*_conv(32, 64, 3, 2), nn.ReLU()))]
        )
        self.stage3 = nn.Sequential(_Stage(planes[:3]))
        self.transition3 = nn.ModuleList(
            [nn.Identity(), nn.Identity(), nn.Identity(), nn.Sequential(nn.Sequential(*_conv(64, 128, 3, 2), nn.ReLU()))]
        )
        self.stage4 = nn.Sequential(_Stage(planes))
        self.final_layers = nn.ModuleList([nn.Conv2d(16, FRAMES, 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn1(self.conv1(x)).relu()
        x = self.layer1(self.bn2(self.conv2(x)).relu())
        x = self.stage2([layer(x) for layer in self.transition1])
        x = self.stage3([*x, self.transition2[2](x[-1])])
        x = self.stage4([*x, self.transition3[3](x[-1])])
        return self.final_layers[0](x[0])
