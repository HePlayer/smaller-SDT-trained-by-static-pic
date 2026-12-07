"""Learned one-shot raster handwriting transfer with freely generated topology.

The inputs are single-channel ink images in [0, 1]. The network outputs a dense
ink field. Standard-font pixels and edges are input features only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


def load_ink(path: str | Path, side: int) -> np.ndarray:
    """Produce an antialiased square ink raster, preserving the input framing."""
    with Image.open(path) as source:
        image = source.convert("L")
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    if image.size != (side, side):
        size = tuple(max(1, round(n*side/max(image.size))) for n in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
        square = Image.new("L", (side, side), 255)
        square.paste(image, tuple((side-n)//2 for n in size))
        image = square
    return 255-np.asarray(image, dtype=np.uint8)


def normalize_ink(ink: torch.Tensor) -> torch.Tensor:
    """Normalize scanner contrast while preserving support and spatial variation."""
    # High quantile within non-background ink, implemented as top-k for batched GPU inputs.
    flat = ink.flatten(2)
    peak = flat.topk(max(1, flat.shape[-1]//125), dim=-1).values[..., -1:]
    return ((ink-.025).clamp_min(0) / (peak[..., None]-.025).clamp_min(.22)).clamp_max(1)


BOX_EXTENT = .76


def ink_box(ink: torch.Tensor) -> torch.Tensor:
    """Return [center_x, center_y, half_width, half_height] in grid coordinates."""
    weight = (normalize_ink(ink)-.25).clamp_min(0)
    ranges = []
    for dim in (2, 3):
        mass = weight.sum(dim).squeeze(1)
        integral = mass.cumsum(1)
        total = integral[:, -1:]
        lo = (integral < .012*total).sum(1)
        hi = (integral < .988*total).sum(1)
        centers = (lo+hi).float()/(mass.shape[1]-1)-1
        half_extent = ((hi-lo).float()/(mass.shape[1]-1)).clamp(.10, 1.)
        blank = total[:, 0] <= 0
        ranges.append((torch.where(blank, 0., centers), torch.where(blank, BOX_EXTENT, half_extent)))
    return torch.stack((ranges[0][0], ranges[1][0], ranges[0][1], ranges[1][1]), 1)


def remap_box(image: torch.Tensor, box: torch.Tensor, restore: bool = False) -> torch.Tensor:
    """Move a dense image between its native frame and a standardized box."""
    center = box[:, :2]
    scale = box[:, 2:] / BOX_EXTENT
    if restore:
        scale = scale.reciprocal()
        center = -scale*center
    affine = torch.cat((torch.diag_embed(scale), center[:, :, None]), 2)
    grid = F.affine_grid(affine.float(), image.shape, align_corners=True)
    return F.grid_sample(image.float(), grid, align_corners=True)


class Block(nn.Module):
    def __init__(self, incoming: int, outgoing: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(incoming, outgoing, 3, padding=1, stride=stride, bias=False)
        self.norm = nn.GroupNorm(8, outgoing)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.conv(x)))


class StyleBlock(nn.Module):
    def __init__(self, incoming: int, width: int, style_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(incoming, width, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(8, width)
        self.affine = nn.Linear(style_dim, 2*width)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        gain, bias = self.affine(style).chunk(2, dim=1)
        return F.silu(self.norm(self.conv(x))*(1+gain[:, :, None, None])+bias[:, :, None, None])


class ReferenceEncoder(nn.Module):
    """Encode the ink geometry of a single example, independent of target content."""

    def __init__(self) -> None:
        super().__init__()
        self.style_cnn = nn.Sequential(
            Block(1, 24, 2), Block(24, 48, 2), Block(48, 64, 2), Block(64, 96, 2),
        )
        self.style_projection = nn.Sequential(nn.Linear(96*2+4, 128), nn.SiLU(),
                                              nn.Linear(128, 96))

    def encode_style(self, reference: torch.Tensor) -> torch.Tensor:
        shape = normalize_ink(reference)
        feature = self.style_cnn(shape)
        moment = feature.float().mean((2, 3))
        spread = (feature.float().var((2, 3), unbiased=False)+1e-5).sqrt()
        mass = shape.sum((2, 3)).clamp_min(1e-4)
        coords = torch.linspace(-1, 1, shape.shape[-1], device=shape.device)
        x_center = (shape*coords).sum((2, 3))/mass
        y_center = (shape*coords[:, None]).sum((2, 3))/mass
        x = coords-x_center[:, :, None, None]
        y = coords[:, None]-y_center[:, :, None, None]
        xx = ((shape*x.square()).sum((2, 3))/mass+1e-5).sqrt()
        yy = ((shape*y.square()).sum((2, 3))/mass+1e-5).sqrt()
        tilt = (shape*x*y).sum((2, 3))/(mass*xx*yy)
        geometry = torch.cat((xx, yy, tilt, shape.mean((2, 3))), dim=1)
        return self.style_projection(torch.cat((moment, spread, 3*geometry), dim=1))


class InkTransfer(ReferenceEncoder):
    """Compact deterministic raster ablation."""

    def __init__(self, use_flow: bool = False, align_boxes: bool = False,
                 predict_centerline: bool = False, reference_centerline_mix: float = 0.,
                 relative_style: bool = False, sdt_style_dim: int = 0,
                 sdt_style_limit: float = 0., local_content_gate: bool = False,
                 local_content_strength: float = 1., reference_layout: bool = False) -> None:
        super().__init__()
        self.use_flow = use_flow
        self.align_boxes = align_boxes
        if local_content_gate and not (use_flow and predict_centerline):
            raise ValueError("Local content gating requires flow and a centerline head")
        if not 0. <= local_content_strength <= 1.:
            raise ValueError("Local content strength must be in [0, 1]")
        if reference_layout and not local_content_gate:
            raise ValueError("Reference layout needs a local content gate")
        self.local_content_strength = local_content_strength
        if not 0 <= reference_centerline_mix <= 1:
            raise ValueError("reference_centerline_mix must be between zero and one")
        self.reference_centerline_mix = reference_centerline_mix
        self.sdt_style_adapter = None
        self.sdt_style_limit = sdt_style_limit
        if sdt_style_dim:
            self.sdt_style_adapter = nn.Sequential(
                nn.Linear(sdt_style_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 96)
            )
            nn.init.zeros_(self.sdt_style_adapter[-1].weight)
            nn.init.zeros_(self.sdt_style_adapter[-1].bias)
        if relative_style:
            self.relative_encoder = nn.Sequential(Block(3, 32, 2), Block(32, 48, 2),
                                                  Block(48, 64, 2), Block(64, 80, 2))
            self.relative_project = nn.Sequential(nn.Linear(160, 128), nn.SiLU(),
                                                  nn.Linear(128, 96))
            nn.init.zeros_(self.relative_project[-1].weight)
            nn.init.zeros_(self.relative_project[-1].bias)
        else:
            self.relative_encoder = None
        self.start = Block(1, 24)
        self.down1 = Block(24, 40, 2)
        self.down2 = Block(40, 64, 2)
        self.down3 = Block(64, 96, 2)
        self.down4 = Block(96, 128, 2)
        self.mid1 = StyleBlock(128, 128, 96)
        self.mid2 = StyleBlock(128, 128, 96)
        self.up = nn.ModuleList([
            StyleBlock(128+96, 96, 96), StyleBlock(96+64, 64, 96),
            StyleBlock(64+40, 48, 96), StyleBlock(48+24, 32, 96),
        ])
        self.ink_head = nn.Conv2d(32, 1, 3, padding=1)
        nn.init.constant_(self.ink_head.bias, -2)
        self.centerline_head = nn.Conv2d(32, 1, 3, padding=1) if predict_centerline else None
        self.content_gate = None
        if local_content_gate:
            self.content_gate = nn.Sequential(StyleBlock(35, 32, 96), Block(32, 24), nn.Conv2d(24, 2, 3, padding=1))
            nn.init.zeros_(self.content_gate[-1].weight)
            nn.init.zeros_(self.content_gate[-1].bias)
        self.reference_keys = None
        if reference_layout:
            self.reference_keys = nn.Sequential(Block(1,24,2), Block(24,24,2))
            self.reference_values = nn.Sequential(Block(3,24,2), Block(24,24,2))
            self.reference_blend = nn.Conv2d(32,24,1)
            self.reference_correction = nn.Conv2d(24,2,3,padding=1,bias=False)
            nn.init.zeros_(self.reference_correction.weight)
        if use_flow:
            self.flow = nn.Conv2d(96, 2, 3, padding=1)
            nn.init.zeros_(self.flow.weight)
            nn.init.zeros_(self.flow.bias)
        if align_boxes:
            self.box_head = nn.Sequential(nn.Linear(128+96, 96), nn.SiLU(), nn.Linear(96, 4))

    def encode_style(self, reference: torch.Tensor,
                     reference_form: torch.Tensor | None = None,
                     sdt_features: torch.Tensor | None = None) -> torch.Tensor:
        original = reference
        if self.reference_centerline_mix:
            clean = normalize_ink(reference)
            center = soft_centerline(((clean-.34)*2+.5).clamp(0, 1))
            thin = F.max_pool2d(center, 3, stride=1, padding=1)
            reference = torch.lerp(clean, thin, self.reference_centerline_mix)
        latent = super().encode_style(reference)
        if self.sdt_style_adapter is not None:
            if sdt_features is None:
                raise ValueError("This raster checkpoint requires its frozen SDT reference extractor")
            offset = self.sdt_style_adapter(sdt_features)
            if self.sdt_style_limit > 0:
                offset = self.sdt_style_limit*offset.tanh()
            latent = latent+offset
        if not self.uses_reference_form or reference_form is None:
            return latent
        observed = remap_box(normalize_ink(original), ink_box(original))
        standard = remap_box(reference_form, ink_box(reference_form))
        contrast = torch.cat((observed, standard, observed-standard), 1)
        if self.relative_encoder is not None:
            features = self.relative_encoder(contrast)
            summary = torch.cat((features.mean((2, 3)), features.amax((2, 3))), 1)
            latent = latent+self.relative_project(summary)
        if self.reference_keys is not None:
            keys = self._layout_tokens(self.reference_keys(standard))
            values = self._layout_tokens(self.reference_values(contrast))
            latent = torch.cat((latent,keys.flatten(1),values.flatten(1)),dim=1)
        return latent

    @property
    def uses_reference_form(self) -> bool:
        return self.relative_encoder is not None or self.reference_keys is not None

    @staticmethod
    def _layout_tokens(features: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(features,(8,8)).flatten(2).transpose(1,2)

    def _local_reference_correction(self, deformed: torch.Tensor, target_features: torch.Tensor,
                                    layout: torch.Tensor) -> torch.Tensor:
        key,value = layout.reshape(len(layout),2,64,24).unbind(1)
        reference_query = self._layout_tokens(self.reference_keys(deformed))
        similarity = 7.*(F.normalize(reference_query,dim=-1)@F.normalize(key,dim=-1).transpose(1,2))
        matched = (similarity.softmax(-1)@value).transpose(1,2).reshape(len(layout),24,8,8)
        matched = F.interpolate(matched,size=deformed.shape[-2:],mode="bilinear",align_corners=False)
        return self.reference_correction(matched*self.reference_blend(target_features).sigmoid())

    def predict_in_box(self, content: torch.Tensor, style: torch.Tensor,
                       template_info: dict[str, torch.Tensor] | None = None
                       ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        layout = style[:,96:]
        style = style[:,:96]
        if self.align_boxes:
            content = remap_box(content, ink_box(content))
        x0 = self.start(content)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        box = None
        if self.align_boxes:
            box_raw = self.box_head(torch.cat((x4.mean((2, 3)), style), 1)).float()
            box = torch.cat((.5*box_raw[:, :2].tanh(), .10+.85*box_raw[:, 2:].sigmoid()), 1)
        x = x4+self.mid2(self.mid1(x4, style), style)
        for layer, skip in zip(self.up, (x3, x2, x1, x0)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat((x, skip), dim=1), style)
            if self.use_flow and skip is x3:
                flow = self.flow(x)
        logits = self.ink_head(x)
        centerline = self.centerline_head(x) if self.centerline_head is not None else None
        if self.use_flow:
            height, width = content.shape[-2:]
            ys = torch.linspace(-1, 1, height, device=x.device)
            xs = torch.linspace(-1, 1, width, device=x.device)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            amplitude = .22 if self.align_boxes else .65
            offsets = amplitude*F.interpolate(flow.float(), size=(height, width), mode="bilinear",
                                        align_corners=True).tanh()
            grid = torch.stack((xx, yy), -1) + offsets.permute(0, 2, 3, 1)
            deformed = F.grid_sample(content.float(), grid, align_corners=True)
            # A finite logit bias preserves a learned content cue. The ink head
            # can erase it or add a stroke at any pixel.
            logits = logits + 4*deformed
            if template_info is not None:
                template_info["support"] = deformed
            if self.content_gate is not None and self.local_content_strength:
                ink = logits.sigmoid()
                ridge = centerline.float().sigmoid()
                inputs = torch.cat((x,deformed,ink,ridge),dim=1)
                layers = self.content_gate
                correction = layers[2](layers[1](layers[0](inputs,style))).float()
                if self.reference_keys is not None and layout.numel():
                    correction = correction+self._local_reference_correction(deformed,x,layout).float()
                correction = correction.tanh()
                nearby = F.max_pool2d(torch.maximum(deformed,ridge),9,stride=1,padding=4)
                delta = 3.6*deformed*correction[:,:1]+2.5*nearby*(1-deformed)*correction[:,1:]
                logits = logits+self.local_content_strength*delta
        return logits, box, centerline

    def generate_in_box(self, content: torch.Tensor, style: torch.Tensor
                        ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits, box, _ = self.predict_in_box(content, style)
        return logits, box

    def decode_geometry(self, content: torch.Tensor, style: torch.Tensor
                        ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits, box, center = self.predict_in_box(content, style)
        ink = logits.float().sigmoid()
        ridge = center.float().sigmoid() if center is not None else None
        if box is not None:
            ink = remap_box(ink, box, restore=True)
            if ridge is not None:
                ridge = remap_box(ridge, box, restore=True)
        return ink, ridge

    def decode(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        logits, box = self.generate_in_box(content, style)
        if box is not None:
            ink = remap_box(logits.float().sigmoid(), box, restore=True)
            return torch.logit(ink, eps=1e-5)
        return logits

    def forward(self, content: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return self.decode(content, self.encode_style(reference))


def _erosion(x: torch.Tensor) -> torch.Tensor:
    return torch.minimum(-F.max_pool2d(-x, (3, 1), stride=1, padding=(1, 0)),
                         -F.max_pool2d(-x, (1, 3), stride=1, padding=(0, 1)))


def soft_centerline(x: torch.Tensor, steps: int = 4) -> torch.Tensor:
    """Differentiable thinning for the topology loss."""
    def opening(z):
        return F.max_pool2d(_erosion(z), 3, stride=1, padding=1)

    center = (x-opening(x)).relu()
    for _ in range(steps):
        x = _erosion(x)
        delta = (x-opening(x)).relu()
        center = center+(delta-center*delta).relu()
    return center


def raster_loss(logits: torch.Tensor, target: torch.Tensor, topology_weight: float,
                difference_weight: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Targets alternate writer A/B for the same character in each neighboring pair."""
    logits = logits.float()
    pred = logits.sigmoid()
    local = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    reconstruction = (local*(1+4*target)).mean()
    eps = 1e-5
    dice = 1-(2*(pred*target).sum((1, 2, 3))+eps)/(
        pred.square().sum((1, 2, 3))+target.square().sum((1, 2, 3))+eps
    )
    # Symmetric centerline coverage penalizes gaps and stray bridges in the real ink.
    target_line = soft_centerline(target)
    pred_line = soft_centerline(pred)
    precision = ((pred_line*target).sum((1, 2, 3))+eps)/(pred_line.sum((1, 2, 3))+eps)
    recall = ((target_line*pred).sum((1, 2, 3))+eps)/(target_line.sum((1, 2, 3))+eps)
    topology = (1-(2*precision*recall)/(precision+recall+eps)).mean()
    # Matching writer differences at coarser scales rewards learning writer-specific
    # geometry even when many standard-font strokes are shared by the two targets.
    delta = pred[::2]-pred[1::2]
    wanted = target[::2]-target[1::2]
    difference = sum(
        (F.avg_pool2d(delta, scale)-F.avg_pool2d(wanted, scale)).abs().mean()
        for scale in (2, 4)
    )
    total = reconstruction+.70*dice.mean()+topology_weight*topology+difference_weight*difference
    return total, {"raster": total, "topology": topology, "writer_difference": difference}


def junction_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Supervise short uninterrupted ink runs and the differences between authors."""
    # Grow a thin line cheaply so a one-pixel offset does not reverse a junction label.
    predicted = F.max_pool2d(logits.float().sigmoid(), 3, stride=1, padding=1)
    desired = F.max_pool2d(target, 3, stride=1, padding=1)
    total = logits.new_zeros((), dtype=torch.float32)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        def runs(image):
            ends = (torch.roll(image, (dy, dx), (-2, -1)),
                    torch.roll(image, (-dy, -dx), (-2, -1)))
            return torch.minimum(image, torch.minimum(*ends))[:, :, 1:-1, 1:-1]
        p, t = runs(predicted), runs(desired)
        wanted = t[::2]-t[1::2]
        received = p[::2]-p[1::2]
        importance = wanted.abs()
        total = total+(importance*(wanted-received).abs()).sum()/importance.sum().clamp_min(1)
    return total/4
