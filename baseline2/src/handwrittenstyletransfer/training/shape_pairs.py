"""Find real training glyphs with similar cross-character writing geometry."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from ..common.config import fingerprint
from ..models.raster import ink_box, normalize_ink, remap_box, soft_centerline


def raster_shape_features(raster: torch.Tensor) -> torch.Tensor:
    image = remap_box(normalize_ink(raster), ink_box(raster))
    line = soft_centerline(((image-.34)*2+.50).clamp(0., 1.), steps=3)
    near = F.max_pool2d(line, 3, stride=1, padding=1)
    geometry = torch.cat((near, .45*image), dim=1)
    return F.adaptive_avg_pool2d(geometry, 10).flatten(1)


@torch.no_grad()
def glyph_writer_profiles(glyphs: np.ndarray, writers: list[str], codes: list[str], split: int,
                          cache: Path, device: torch.device, source: str) -> torch.Tensor:
    """Encode shape variations relative to each glyph's training population."""
    key = fingerprint([1, source, glyphs.shape, writers, codes, split])
    path = cache/f"shape_profiles_{key}.npy"
    if path.is_file():
        return torch.as_tensor(np.load(path,allow_pickle=False),device=device)
    print(f"Measuring glyph geometry for {len(writers)} writers and {len(codes)} characters",flush=True)
    rng = torch.Generator(device="cpu").manual_seed(173)
    projection = torch.linalg.qr(torch.randn((200,40),generator=rng),mode="reduced")[0].to(device)
    flat = glyphs.reshape(-1,*glyphs.shape[2:])
    features = torch.empty(len(flat),40,device=device)
    for start in range(0,len(flat),512):
        raster = torch.from_numpy(flat[start:start+512]).to(device=device,dtype=torch.float32)[:,None]/255
        features[start:start+len(raster)] = raster_shape_features(raster) @ projection
    features = features.reshape(*glyphs.shape[:2],-1)
    median = features[:split].mean(0)
    scale = features[:split].std(0).clamp_min(.045)
    encodings = ((features-median)/scale).clamp(-3.,3.)
    training = encodings[:split].flatten(1)
    relation = training@training.T/training.shape[1]
    values,vectors = torch.linalg.eigh(relation)
    rank = min(12,split-1)
    # Stable cross-glyph changes dominate sporadic quirks from a single character.
    factors = vectors[:,-rank:]*(values[-rank:].clamp_min(0)*split).sqrt()
    x = encodings[:split].transpose(0,1)
    xt = x.transpose(1,2)
    shrink = .48*split*torch.eye(x.shape[-1],device=device)
    regressor = torch.linalg.solve(xt@x+shrink,xt@factors)
    fit = torch.einsum('wcd,cdf->wcf',encodings,regressor)
    fit = (fit/fit[:split].flatten(0,1).std(0).clamp_min(.10)).clamp(-3.5,3.5)
    cache.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=cache,suffix='.tmp',delete=False) as stream:
        np.save(stream,fit.cpu().numpy())
        temporary = Path(stream.name)
    temporary.replace(path)
    return fit


@torch.no_grad()
def rare_target_weights(glyphs: torch.Tensor, available: torch.Tensor, boost: float, neighbors: int,
                        lower: float, upper: float) -> torch.Tensor:
    """Spend more target draws on locally uncommon, supported same-character forms."""
    writers, codes = glyphs.shape[:2]
    flattened = glyphs.flatten(0, 1)
    features = torch.empty((len(flattened), 200), device=glyphs.device)
    for start in range(0, len(flattened), 512):
        raster = flattened[start:start+512, None].float()/255
        features[start:start+len(raster)] = raster_shape_features(raster)
    features = features.reshape(writers, codes, -1).transpose(0, 1)
    weights = torch.ones_like(available, dtype=torch.float32)
    diagonal = torch.eye(writers, device=glyphs.device, dtype=torch.bool)
    neighbors = min(neighbors, writers-1)
    for start in range(0, codes, 32):
        forms = features[start:start+32].contiguous()
        present = available[:, start:start+32].T
        lengths = forms.square().sum(-1)
        distances = lengths[:, :, None]+lengths[:, None, :]-2*(forms @ forms.transpose(1, 2))
        distances.masked_fill_(~present[:, None, :] | diagonal, torch.inf)
        density = distances.clamp_min_(0).topk(neighbors, dim=-1, largest=False).values.mean(-1)
        order = density.masked_fill(~present, torch.inf).argsort(dim=-1, stable=True)
        rank = order.argsort(dim=-1)/(present.sum(-1, keepdim=True)-1).clamp_min(1)
        uncommon = present & density.isfinite() & (rank >= lower) & (rank <= upper)
        weights[:, start:start+len(forms)] = torch.where(uncommon.T, boost, 1.)
    return weights


def shape_matched_writers(profile: torch.Tensor, writer: torch.Tensor, target: torch.Tensor,
                          reference: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Select a real target example whose visible style agrees with the observed reference."""
    style = profile[writer,reference]
    cross = style.reshape(-1,2,style.shape[-1]).flip(1).reshape_as(style)
    inventory = profile[:,target].transpose(0,1)
    own = (inventory-style[:,None]).square().mean(-1)
    other = (inventory-cross[:,None]).square().mean(-1)
    gain = own-.28*other
    options = gain.topk(min(8,len(profile)),dim=1,largest=False)
    probability = torch.softmax(-(options.values-options.values.min(1,keepdim=True).values)/.13,dim=1)
    pick = torch.multinomial(probability,num_samples=1,generator=generator)
    return options.indices.gather(1,pick).squeeze(1)
