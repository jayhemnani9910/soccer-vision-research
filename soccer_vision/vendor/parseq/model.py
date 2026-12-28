"""The PARSeq text reader, for inference only. From https://github.com/baudm/parseq, commit 1902db043c02.

SPDX-License-Identifier: Apache-2.0. Copyright 2022 Darwin Bautista (see LICENSE).
Changed: written shorter here, without training. The layers and their names are the same, so the published weights fit.
"""

import math

import torch
from timm.models.vision_transformer import VisionTransformer
from torch import nn

SIZE = (32, 128)  # height and width of the pictures it takes
WIDTH, LONGEST = 384, 25
CHARACTERS = 94  # digits, letters and signs. 0 is the end of the text, 1 to 10 are the digits 0 to 9
END, BEGIN = 0, CHARACTERS + 1


class _Embedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(CHARACTERS + 3, WIDTH)

    def forward(self, tokens):
        return math.sqrt(WIDTH) * self.embedding(tokens)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(WIDTH, 12, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(WIDTH, 12, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)
        self.norm1, self.norm2, self.norm_q, self.norm_c = (nn.LayerNorm(WIDTH) for _ in range(4))

    def forward(self, query, text, picture, hidden, ended):
        text = self.norm_c(text)
        x = query + self.self_attn(self.norm_q(query), text, text, attn_mask=hidden, key_padding_mask=ended, need_weights=False)[0]
        x = x + self.cross_attn(self.norm1(x), picture, picture, need_weights=False)[0]
        return x + self.linear2(nn.functional.gelu(self.linear1(self.norm2(x))))


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers, self.norm = nn.ModuleList([_Layer()]), nn.LayerNorm(WIDTH)

    def forward(self, *inputs):
        return self.norm(self.layers[0](*inputs))


class PARSeq(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = VisionTransformer(
            SIZE, (4, 8), embed_dim=WIDTH, depth=12, num_heads=6, num_classes=0, global_pool="", class_token=False
        )
        self.decoder = _Decoder()
        self.head = nn.Linear(WIDTH, CHARACTERS + 1)
        self.text_embed = _Embedding()
        self.pos_queries = nn.Parameter(torch.zeros(1, LONGEST + 1, WIDTH))

    def forward(self, images: torch.Tensor, length: int) -> torch.Tensor:
        """Scores for each character at the first `length` places and the one after. Images go from -1 to 1."""
        picture = self.encoder.forward_features(images)
        steps = length + 1
        places = self.pos_queries[:, :steps].expand(len(images), -1, -1)
        later = torch.ones(steps, steps, dtype=torch.bool, device=images.device).triu(1)
        tokens = torch.full((len(images), 1), BEGIN, device=images.device)
        scores = []
        for i in range(steps):  # one character after the other
            scores.append(self.head(self.decoder(places[:, i : i + 1], self._text(tokens), picture, later[i : i + 1, : i + 1], None)))
            tokens = torch.cat([tokens, scores[-1].argmax(-1)], 1)
        # then each once more, knowing the others
        tokens = tokens[:, :steps]
        ended = (tokens == END).cumsum(-1) > 0
        others = later & ~torch.ones_like(later).triu(2)
        return self.head(self.decoder(places, self._text(tokens), picture, others, ended))

    def _text(self, tokens):
        text = self.text_embed(tokens)
        return torch.cat([text[:, :1], text[:, 1:] + self.pos_queries[:, : tokens.shape[1] - 1]], 1)
