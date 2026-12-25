"""DINOv2 ViT-S/14 (Meta, Apache-2.0), only what is needed to describe the places of a picture.

It reads ``pytorch_model.bin`` of ``facebook/dinov2-small`` and gives the same numbers as transformers, which not every
environment has that colours stills.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

WIDTH, HEADS, BLOCKS, PATCH = 384, 6, 12, 14
_MEAN, _SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6), nn.LayerNorm(WIDTH, eps=1e-6)
        self.query, self.key, self.value, self.dense = (nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)
        self.scale1, self.scale2 = nn.Parameter(torch.ones(WIDTH)), nn.Parameter(torch.ones(WIDTH))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        given = self.norm1(x)
        parts = (layer(given).unflatten(-1, (HEADS, -1)).transpose(1, 2) for layer in (self.query, self.key, self.value))
        x = x + self.scale1 * self.dense(F.scaled_dot_product_attention(*parts).transpose(1, 2).flatten(2))
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class DinoV2Small(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.places = nn.Parameter(torch.zeros(1, 1 + 37 * 37, WIDTH))
        self.patches = nn.Conv2d(3, WIDTH, PATCH, PATCH)
        self.blocks = nn.ModuleList(_Block() for _ in range(BLOCKS))
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)

    def forward(self, grey: torch.Tensor) -> torch.Tensor:
        """Grey pictures (pictures, height, width) from 0 to 1, sides divisible by 14 -> (pictures, places, 384)."""
        mean, spread = (grey.new_tensor(value).view(1, 3, 1, 1) for value in (_MEAN, _SPREAD))
        x = self.patches((grey[:, None] - mean) / spread)
        size = x.shape[-2:]
        places = self.places[:, 1:].transpose(1, 2).unflatten(-1, (37, 37))
        places = F.interpolate(places, size=size, mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)
        x = x.flatten(2).transpose(1, 2) + places
        x = torch.cat([(self.cls + self.places[:, :1]).expand(len(x), -1, -1), x], 1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 1:]


_NAMES = {
    "embeddings.cls_token": "cls",
    "embeddings.position_embeddings": "places",
    "embeddings.patch_embeddings.projection": "patches",
    "layernorm": "norm",
    "attention.attention.": "",
    "attention.output.": "",
    "layer_scale1.lambda1": "scale1",
    "layer_scale2.lambda1": "scale2",
    "mlp.": "",
    "encoder.layer.": "blocks.",
}


def load_dinov2(path: Path, device: torch.device | str = "cpu") -> DinoV2Small:
    weights = {}
    for name, value in torch.load(path, map_location="cpu", weights_only=True).items():
        for theirs, ours in _NAMES.items():
            name = name.replace(theirs, ours)
        weights[name] = value
    weights.pop("embeddings.mask_token", None)
    model = DinoV2Small()
    model.load_state_dict(weights)
    return model.to(device).eval()
