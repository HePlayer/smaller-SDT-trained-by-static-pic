"""Bounded deformation of rendered candidate ink using a same-glyph reference pair."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from .guide_render import _same_regions, _sharpen_coverage
from ..geometry.ink_shape import centerline_distance, describe_ink, edge_contrast, stroke_stats
from ..models.raster import BOX_EXTENT, Block, ink_box, load_ink, normalize_ink, remap_box


SIDE = 64
INK_FLOW_VARIANTS = ("cubic", "unwarped", "low_flow", "more_flow", "contrast_guard")


@dataclass(frozen=True)
class InkQualitySelector:
    scale: np.ndarray
    weights: np.ndarray
    threshold: float

    @classmethod
    def load(cls, path: str | Path, checkpoint: str | Path) -> InkQualitySelector:
        saved = json.loads(Path(path).read_text(encoding="utf8"))
        digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        if (saved.get("format_version") != 1 or saved.get("flow_sha256") != digest
                or tuple(saved.get("variants", ())) != INK_FLOW_VARIANTS):
            raise ValueError("Ink quality selector does not match the ink flow checkpoint or variant order")
        scale = np.asarray(saved["scale"], dtype=float)
        weights = np.asarray(saved["weights"], dtype=float)
        threshold = float(saved["threshold"])
        length = len(INK_FLOW_VARIANTS)+2
        if (scale.shape != (length,) or weights.shape != scale.shape
                or not np.isfinite(scale).all() or not np.isfinite(weights).all()
                or (scale <= 0).any() or not np.isfinite(threshold) or threshold < 0):
            raise ValueError("Invalid ink quality selector coefficients")
        return cls(scale, weights, threshold)

    def choose(self, candidates: list[Image.Image]) -> int:
        if all(candidate is candidates[0] for candidate in candidates[1:]):
            return 0
        penalty, measurements = ink_variant_measurements(candidates)
        cue = ink_quality_cues(penalty, measurements)
        gain = (cue/self.scale) @ self.weights
        best = int(np.argmax(gain))
        return best if gain[best] > self.threshold else 0


class PairedInkFlow(nn.Module):
    """Transfer local differences between two writers of the same reference glyph."""

    def __init__(self):
        super().__init__()
        self.shape = nn.Sequential(Block(2,16,2),Block(16,24,2),nn.AvgPool2d(2))
        self.delta = nn.Sequential(Block(1,16,2),Block(16,24,2),nn.AvgPool2d(2))
        self.local = nn.Sequential(Block(48,32),Block(32,24))
        self.flow = nn.Sequential(Block(26,24),nn.Conv2d(24,2,3,padding=1))
        nn.init.zeros_(self.flow[-1].weight)
        nn.init.zeros_(self.flow[-1].bias)

    @staticmethod
    def tokens(features):
        return features.flatten(2).transpose(1,2).unsqueeze(1)

    def conditioned_features(self, draft, content, reference, donor, reference_form):
        shape = self.shape(torch.cat((draft,content),1))
        key = self.shape(torch.cat((donor,reference_form),1))
        difference = self.delta(reference-donor)
        local = F.scaled_dot_product_attention(self.tokens(shape),self.tokens(key),self.tokens(difference))
        local = local[:,0].transpose(1,2).reshape_as(shape)
        hint = self.local(torch.cat((shape,local),1))
        hint = F.interpolate(hint,size=draft.shape[-2:],mode='bilinear',align_corners=False)
        return torch.cat((hint,draft,content),1)

    def forward(self, draft, content, reference, donor, reference_form):
        raw = self.flow(self.conditioned_features(draft,content,reference,donor,reference_form))
        support = F.max_pool2d(draft,7,stride=1,padding=3)
        return 1.45*F.avg_pool2d(raw,5,stride=1,padding=2).tanh()*support


def aligned_ink(tensor):
    return remap_box(normalize_ink(tensor),ink_box(tensor))


def read_aligned_ink(path,device):
    loaded = torch.as_tensor(load_ink(path,SIDE),device=device)[None,None].float()/255.
    return aligned_ink(loaded)


def _limit_sample_range(ink: np.ndarray, coordinates: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Keep a cubic sample within the ink range of its enclosing pixel cell."""
    y, x = coordinates
    height, width = ink.shape
    inside = (y >= 0) & (y <= height - 1) & (x >= 0) & (x <= width - 1)
    y0 = np.floor(y[inside]).astype(np.intp)
    x0 = np.floor(x[inside]).astype(np.intp)
    y1 = (y0 + 1).clip(max=height - 1)
    x1 = (x0 + 1).clip(max=width - 1)
    corners = (ink[y0, x0], ink[y0, x1], ink[y1, x0], ink[y1, x1])
    values[inside] = np.clip(values[inside], np.minimum.reduce(corners), np.maximum.reduce(corners))
    return values


def _warp(ink, field, interpolation="cubic"):
    if interpolation not in ("cubic", "bounded_cubic", "linear"):
        raise ValueError(f"Unknown ink flow interpolation: {interpolation}")
    cutoff = max(.11,.5*float(np.quantile(ink,.992)))
    original_mask = ink>=cutoff
    pixels = np.indices(ink.shape,dtype=float)
    order = 1 if interpolation == "linear" else 3
    source = ndimage.spline_filter(ink,order=3,mode='mirror') if order == 3 else ink
    for factor in (1.,.5,.25):
        locations = pixels-factor*field.transpose(2,0,1)
        warped = ndimage.map_coordinates(source,locations,order=order,mode='constant',cval=0.,prefilter=False)
        if interpolation == "bounded_cubic":
            warped = _limit_sample_range(ink,locations,warped)
        warped = warped.clip(0.,1.)
        if _same_regions(original_mask,warped>=cutoff):
            return Image.fromarray(np.rint((1.-warped)*255).astype(np.uint8))
    return None


def prepare_ink_flow(images, device):
    """Align ink for the network while retaining the original pixel frame."""
    pixels = np.stack([1.-np.asarray(image,dtype=np.float32)/255. for image in images])
    original = torch.as_tensor(pixels[:,None],device=device)
    box = ink_box(original)
    low = F.interpolate(remap_box(normalize_ink(original),box),size=(SIDE,SIDE),mode='bilinear',align_corners=True)
    return pixels,box,low


def native_sampling_field(box, flow, size, amount=.5):
    """Return bounded inverse-sampling offsets in output x/y pixels."""
    native = F.interpolate(flow,size=size,mode='bilinear',align_corners=True)
    native = remap_box(native,box,restore=True)*(box[:,2:,None,None]/BOX_EXTENT)
    native = native*(amount*(size[-1]-1)/(SIDE-1))
    limit = (2.4/native.norm(dim=1,keepdim=True).clamp_min(1.e-6)).clamp_max(1.)
    return (native*limit).permute(0,2,3,1)


def restore_warped_edges(image, warped, movement):
    """Restore edge contrast only where the ink was displaced."""
    raw = np.asarray(warped,dtype=np.float32)
    gray = int(np.quantile(np.asarray(image),.009))
    restored = np.asarray(_sharpen_coverage(warped,gray),dtype=np.float32)
    blend = ((movement-.04)/.12).clip(0.,1.)
    return Image.fromarray(np.rint(raw+(restored-raw)*blend).astype(np.uint8))


def recover_ink_edges(image: Image.Image) -> Image.Image:
    """Increase edge contrast while preserving both masks used for glyph measurements."""
    before = 1.-np.asarray(image,dtype=np.float32)/255.
    if not np.any(before):
        return image
    gray = int(np.quantile(np.asarray(image),.009))
    sharpened = _sharpen_coverage(image,gray)
    after = 1.-np.asarray(sharpened,dtype=np.float32)/255.
    # Tonal adjustment can change the adaptive threshold on pale input.
    thresholds = [max(.11,.5*float(np.quantile(ink,.992))) for ink in (before,after)]
    if (np.array_equal(before>=.5,after>=.5)
            and np.array_equal(before>=thresholds[0],after>=thresholds[1])
            and edge_contrast(after)>edge_contrast(before)):
        return sharpened
    return image


@torch.inference_mode()
def render_ink_flow(images, pixels, box, flow, amount=.5, restore_edge=True, *, interpolation="cubic",
                    preserve_contrast=False):
    """Move opaque stroke coverage with a field expressed in the output image frame."""
    native = native_sampling_field(box,flow,pixels.shape[-2:],amount)
    shifts = -native[..., [1,0]].cpu().numpy()
    frames = []
    for image,ink,field in zip(images,pixels,shifts):
        movement = np.linalg.norm(field,axis=-1)
        if movement.max()<.08:
            frames.append(image)
            continue
        acted = _warp(ink,field,interpolation)
        if acted is not None and restore_edge:
            acted = restore_warped_edges(image,acted,movement)
        if acted is not None and preserve_contrast:
            processed = 1.-np.asarray(acted,dtype=np.float32)/255.
            if edge_contrast(processed)<edge_contrast(ink):
                acted = None
        frames.append(acted if acted is not None and acted.tobytes()!=image.tobytes() else image)
    return frames


def ink_flow_variants(frame, pixels, box, flow):
    """Render different amounts from a shared displacement field."""
    options = [render_ink_flow([frame],pixels,box,flow,amount=amount,interpolation=interpolation,
                               preserve_contrast=guard)[0]
               for amount,interpolation,guard in ((.5,"cubic",False),(.25,"bounded_cubic",True),
                                                  (.85,"bounded_cubic",True),(.5,"bounded_cubic",True))]
    return [options[0],frame,*options[1:]]


def ink_variant_measurements(frames):
    inks = [1.-np.asarray(frame.convert("L"),dtype=np.float32)/255. for frame in frames]
    measured = [stroke_stats(ink) for ink in inks]
    axes = [describe_ink(ink)[1] for ink in inks]
    original = measured[0]
    penalties = [.35*centerline_distance(axes[0],axis)
                 +.35*max(0.,original["edge_contrast"]-item["edge_contrast"])
                 +.025*max(0.,item["width_px"]-original["width_px"])
                 for axis,item in zip(axes,measured,strict=True)]
    return penalties,measured


def ink_quality_cues(penalties, measurements):
    original = measurements[0]
    return np.column_stack((penalties,
                            [item["width_px"]-original["width_px"] for item in measurements],
                            [item["edge_contrast"]-original["edge_contrast"] for item in measurements],
                            np.eye(len(measurements))[:,1:]))


@torch.inference_mode()
def apply_ink_flow(model, images, canonical, references, donors, reference_form, amount=.5, restore_edge=True,
                   *, interpolation="cubic", preserve_contrast=False):
    """Predict and apply the bounded displacement field to the given ink images."""
    pixels,box,low = prepare_ink_flow(images,canonical.device)
    flow = model(low,canonical,references,donors,reference_form)
    return render_ink_flow(images,pixels,box,flow,amount,restore_edge,interpolation=interpolation,
                           preserve_contrast=preserve_contrast)


@torch.inference_mode()
def apply_selected_ink_flow(model, frame, canonical, reference, donor, reference_form, selector):
    pixels,box,low = prepare_ink_flow([frame],canonical.device)
    flow = model(low,canonical,reference,donor,reference_form)
    variants = ink_flow_variants(frame,pixels,box,flow)
    index = selector.choose(variants)
    return variants[index],INK_FLOW_VARIANTS[index]
