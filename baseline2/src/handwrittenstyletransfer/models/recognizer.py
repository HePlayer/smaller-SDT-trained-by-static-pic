"""Content scoring for ink candidates. The scorer compares identities, not stroke paths."""

import torch
from torch import nn
from torch.nn import functional as F

from .raster import Block, ink_box, normalize_ink, remap_box


class GlyphEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(
            Block(1, 32, 2), Block(32, 48), Block(48, 64, 2), Block(64, 64),
            Block(64, 96, 2), Block(96, 96), Block(96, 128, 2),
        )
        self.project = nn.Linear(128*4, 192)

    def forward(self, ink: torch.Tensor) -> torch.Tensor:
        normalized = normalize_ink(ink)
        x = remap_box(normalized, ink_box(normalized))
        feature = F.adaptive_avg_pool2d(self.blocks(x), 2).flatten(1)
        return F.normalize(self.project(feature).float(), dim=-1)
