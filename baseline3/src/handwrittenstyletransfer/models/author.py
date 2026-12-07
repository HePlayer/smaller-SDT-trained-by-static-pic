"""Compare writing habits across different characters.

Canonical rasters and handwriting contain one channel in [0, 1].
The encoder consumes normalized ink, local centerline evidence, and the
matching canonical raster. It never receives a character or writer ID.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .raster import Block, ink_box, normalize_ink, remap_box, soft_centerline


class AuthorMetric(nn.Module):
    """Writer embedding usable with an entirely held-out author."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            Block(3, 32, 2), Block(32, 48), Block(48, 64, 2),
            Block(64, 64), Block(64, 96, 2), Block(96, 96), Block(96, 128, 2),
        )
        self.project = nn.Sequential(nn.Linear(128*6+4, 160), nn.SiLU(), nn.Linear(160, 96))

    def forward(self, ink: torch.Tensor, form: torch.Tensor,
                aligned: bool = False, framing: torch.Tensor | None = None) -> torch.Tensor:
        ink = normalize_ink(ink.float())
        form = normalize_ink(form.float())
        if not aligned:
            handwriting_box = ink_box(ink)
            ink = remap_box(ink, handwriting_box)
            form = remap_box(form, ink_box(form))
        else:
            handwriting_box = framing if framing is not None else ink_box(ink)
        core = ((ink-.42)*2+.5).clamp(0, 1)
        line = F.max_pool2d(soft_centerline(core, steps=3), 3, stride=1, padding=1)
        feature = self.encoder(torch.cat((core, line, form), dim=1))
        spatial = F.adaptive_avg_pool2d(feature, 2).flatten(1)
        spread = (feature.float().var((2, 3), unbiased=False)+1e-5).sqrt()
        summary = torch.cat((spatial, feature.mean((2, 3)), spread, handwriting_box*2), dim=1)
        return F.normalize(self.project(summary).float(), dim=1)


def contrastive_author_loss(embedding: torch.Tensor, writer_ids: torch.Tensor,
                            temperature: float = .10) -> torch.Tensor:
    """Multiple positives are different characters drawn from the same writer."""
    if len(embedding) < 2:
        return embedding.sum()*0
    similarity = embedding.float()@embedding.float().T/temperature
    diagonal = torch.eye(len(similarity), dtype=torch.bool, device=similarity.device)
    positive = (writer_ids[:, None] == writer_ids[None]) & ~diagonal
    log_z = torch.logsumexp(similarity.masked_fill(diagonal, -torch.inf), 1)
    mean_positive = (similarity*positive).sum(1)/positive.sum(1).clamp_min(1)
    valid = positive.any(1)
    return ((log_z-mean_positive)*valid).sum()/valid.sum().clamp_min(1)


def reference_preference(prediction: torch.Tensor, reference: torch.Tensor,
                         margin: float = .12) -> torch.Tensor:
    """Adjacent samples share glyph content and have distinct reference writers."""
    positive = (prediction*reference).sum(1)
    swapped = (prediction*reference.reshape(-1, 2, reference.shape[1]).flip(1).flatten(0, 1)).sum(1)
    return (1-positive).mean()+2*F.relu(margin+swapped-positive).mean()
