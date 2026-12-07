"""Content alternatives for the separate raster handwriting model."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.morphology import skeletonize
import torch
from torch import nn
from torch.nn import functional as F

from ..models.raster import ink_box, normalize_ink, remap_box, soft_centerline


def load_content_fonts(paths: dict[str, str]) -> dict[str, ImageFont.FreeTypeFont]:
    if not paths or "standard" in paths:
        raise ValueError("Configure at least one font and reserve 'standard' for the dataset glyphs")
    return {name: ImageFont.truetype(str(Path(os.path.expandvars(path)).expanduser()), 156)
            for name, path in paths.items()}


def _read_form(font: ImageFont.FreeTypeFont, code: str) -> Image.Image | None:
    character = chr(int(code, 16))
    mask = font.getmask(character)
    if not mask.getbbox() or bytes(mask) == bytes(font.getmask("\u0378")):
        return None
    x0, y0, x1, y1 = font.getbbox(character)
    rendered = Image.new("L", (x1-x0+8, y1-y0+8))
    ImageDraw.Draw(rendered).text((4-x0, 4-y0), character, font=font, fill=255)
    bounds = rendered.getbbox()
    return rendered.crop(bounds) if bounds else None


def _limit_width(form: np.ndarray, standard: np.ndarray) -> np.ndarray:
    mask = form >= 115
    axis = skeletonize(mask)
    standard_mask = standard >= 115
    standard_axis = skeletonize(standard_mask)
    if not axis.any() or not standard_axis.any():
        return form
    desired = float(np.median(ndimage.distance_transform_edt(standard_mask)[standard_axis]))
    radii = ndimage.distance_transform_edt(mask)
    if np.median(radii[axis]) <= desired+.2:
        return form
    distances, nearest = ndimage.distance_transform_edt(~axis, return_indices=True)
    allowed = desired+.28+.20*np.maximum(0, radii[tuple(nearest)]-desired)
    soft = np.clip(.5+.88*(allowed-distances), 0, 1)
    return np.minimum(form, np.uint8(soft*255+.5))


def render_forms(standard: np.ndarray, code: str, fonts: dict[str, ImageFont.FreeTypeFont]
                 ) -> dict[str, np.ndarray]:
    """Fit each available printed variant into the standard glyph's original bounds."""
    variants = {"standard": standard}
    bounds = Image.fromarray((standard > 80).astype(np.uint8)).getbbox()
    if bounds is None:
        return variants
    x, y, stop_x, stop_y = bounds
    for name, font in fonts.items():
        image = _read_form(font, code)
        if image is not None:
            target = Image.new("L", standard.shape[::-1])
            target.paste(image.resize((stop_x-x, stop_y-y), Image.Resampling.LANCZOS), (x, y))
            variants[name] = _limit_width(np.asarray(target), standard)
    return variants


def form_description(ink: torch.Tensor) -> torch.Tensor:
    """Coarse overlapping maps of ink and line geometry in a fitted glyph box."""
    ink = normalize_ink(ink.float())
    fitted = remap_box(ink, ink_box(ink))
    center = soft_centerline(((fitted-.36)*2+.5).clamp(0, 1))
    center = F.max_pool2d(center, 3, stride=1, padding=1)
    return F.adaptive_avg_pool2d(torch.cat((center, fitted), dim=1), (12, 12)).flatten(1)


def form_distances(observed: torch.Tensor, alternatives: torch.Tensor) -> torch.Tensor:
    """Compare box-normalized low-frequency features of the same glyph."""
    return (observed[:, None]-alternatives).abs().mean(-1)


class FormSelector(nn.Module):
    """Estimate a variant's benefit from a single labeled reference image."""

    def __init__(self, count: int) -> None:
        super().__init__()
        self.letters = nn.Linear(288, 24)
        self.reference = nn.Sequential(nn.Linear(96+2*count, 64), nn.SiLU(), nn.Linear(64, 32))
        self.score = nn.Sequential(nn.Linear(32+24*2+count, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, code: torch.Tensor, reference_fit: torch.Tensor, reference_available: torch.Tensor,
                options: torch.Tensor) -> torch.Tensor:
        batch, count, _ = options.shape
        encoded = self.letters(options)
        fixed = encoded[:, :1].expand(-1, count, -1)
        ref = self.reference(torch.cat((code, reference_fit*12, reference_available.float()), dim=1))
        identities = torch.eye(count, device=options.device, dtype=options.dtype).expand(batch, -1, -1)
        values = torch.cat((ref[:, None].expand(-1, count, -1), fixed, encoded-fixed, identities), dim=-1)
        result = self.score(values).squeeze(-1)
        return result-result[:, :1]


@dataclass
class FormBank:
    pixels: torch.Tensor
    description: torch.Tensor
    available: torch.Tensor
    names: list[str]

    @classmethod
    def build(cls, canonical: np.ndarray, codes: list[str], paths: dict[str, str], device: torch.device) -> FormBank:
        fonts = load_content_fonts(paths)
        names = ["standard", *fonts]
        glyphs = np.empty((len(codes), len(names), *canonical.shape[1:]), dtype=np.uint8)
        available = np.zeros(glyphs.shape[:2], dtype=bool)
        for i, (standard, code) in enumerate(zip(canonical, codes)):
            forms = render_forms(standard, code, fonts)
            for j, name in enumerate(names):
                available[i, j] = name in forms
                glyphs[i, j] = forms.get(name, standard)
        pixels = torch.from_numpy(glyphs).to(device)
        with torch.no_grad():
            chunks = torch.split(pixels.flatten(0, 1), 192)
            description = torch.cat([form_description(chunk[:, None].float()/255) for chunk in chunks])
        return cls(pixels, description.reshape(*available.shape, -1), torch.from_numpy(available).to(device), names)

    def choices(self, target_ids: torch.Tensor, target: torch.Tensor, generator: torch.Generator,
                probability: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Favor alternatives supported by the real target rather than random structural swaps."""
        distances = form_distances(form_description(target), self.description[target_ids])
        # Sample among comparable views. Keep the standard if every alternate has a worse fit.
        supported = self.available[target_ids] & (distances <= distances[:, :1]+.015)
        supported[:, 0] = False
        weights = torch.exp(-(distances-distances.amin(1, keepdim=True))/.019)*supported
        weights[:, 0] = .07
        selection = torch.multinomial(weights, 1, generator=generator).squeeze(1)
        swap = torch.rand(len(target_ids), device=target_ids.device, generator=generator) < probability
        pick = torch.where(swap, selection, 0)
        return self.pixels[target_ids, pick, None].float()/255, distances
