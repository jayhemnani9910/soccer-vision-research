"""The T-DEED network, for inference only. From T-DEED (https://github.com/arturxe2/T-DEED), commit d953b4de8a2a.

SPDX-License-Identifier: GPL-3.0-only. Parts adapted from E2E-Spot (BSD-3-Clause, see LICENSE-E2E-Spot).
"""

import math

import timm
import torch
from torch import nn

from .modules import EDSGPMIXERLayers, FC2Layers, FCLayers


class GatedShift(nn.Module):
    """Gives a quarter of the channels of a convolution a look at the neighbouring frames."""

    def __init__(self, net, clip_len, gate):
        super().__init__()
        self.fold_dim = math.ceil(net.conv.in_channels // 4 / 4) * 4
        self.gs = gate(self.fold_dim, clip_len, 100)
        self.net = net

    def forward(self, x):
        y = torch.zeros_like(x)
        y[:, : self.fold_dim] = self.gs(x[:, : self.fold_dim])
        y[:, self.fold_dim :] = x[:, self.fold_dim :]
        return self.net(y)


class TDEED(nn.Module):
    def __init__(self, gate, heads: list[int], clip_len=100, n_layers=2, sgp_ks=9, sgp_r=4):
        """`heads` lists the number of outputs (classes + background) of each prediction head."""
        super().__init__()
        features = timm.create_model("regnety_008", pretrained=False)
        dim = features.head.fc.in_features
        features.head.fc = nn.Identity()
        for stage in (features.s3, features.s4):
            for block in stage.children():
                block.conv1 = GatedShift(block.conv1, clip_len, gate)
        self._features = features
        self.temp_enc = nn.Parameter(torch.zeros(clip_len, dim))
        self._temp_fine = EDSGPMIXERLayers(dim, clip_len, num_layers=n_layers, ks=sgp_ks, k=sgp_r, concat=True)
        self._pred_fine = FCLayers(dim, heads[0]) if len(heads) == 1 else FC2Layers(dim, heads)
        self._pred_displ = FCLayers(dim, 1)
        self.first_head = heads[0]

    def forward(self, clips):
        """(batch, time, 3, height, width) normalised RGB -> class scores and time offsets per frame."""
        b, t = clips.shape[:2]
        x = self._features(clips.flatten(0, 1)).reshape(b, t, -1) + self.temp_enc
        x = self._temp_fine(x)
        return self._pred_fine(x)[..., : self.first_head], self._pred_displ(x).squeeze(-1)
