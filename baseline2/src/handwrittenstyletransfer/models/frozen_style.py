"""Reuse SDT reference features in the separate raster generator."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .sdt import CompactSDT
from ..training.sdt import build_model, load_checkpoint


class FrozenSDTStyle(nn.Module):
    """Writer and glyph statistics from the original, frozen SDT checkpoint."""

    def __init__(self, checkpoint: str | Path, device: torch.device | str, *,
                 loaded_model: CompactSDT | None = None) -> None:
        super().__init__()
        checkpoint = Path(checkpoint)
        if checkpoint.name == "last.pt" and not checkpoint.is_file():
            checkpoint = checkpoint.with_name("latest.pt")
        self.digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if loaded_model is None:
            saved = load_checkpoint(checkpoint)
            loaded_model = build_model(saved["config"]).to(device)
            loaded_model.load_state_dict(saved["model"])
            loaded_model.eval().requires_grad_(False)
        self.model = loaded_model
        model_config = self.model.config
        self.dimension = 2*int(model_config["d_model"])+int(model_config["projection_dim"])

    @torch.no_grad()
    def forward(self, ink: torch.Tensor) -> torch.Tensor:
        """Encode [B,1,H,W] ink into three normalized reference feature blocks."""
        return self.encode_ink(ink)

    def encode_ink(self, ink: torch.Tensor) -> torch.Tensor:
        """Permit a gradient to the raster while keeping the SDT weights frozen."""
        writer, glyph, _ = self.model.encode_style(ink[:, None].float())
        writer_mean = writer.mean(dim=(1, 2))
        writer_projection = self.model.writer_projection(writer_mean)
        glyph_mean = glyph.mean(dim=(1, 2))
        return torch.cat(tuple(F.normalize(block.float(), dim=1)
                               for block in (writer_mean, writer_projection, glyph_mean)), dim=1)
