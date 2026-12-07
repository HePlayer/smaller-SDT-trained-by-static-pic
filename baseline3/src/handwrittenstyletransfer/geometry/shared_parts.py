"""Optional one-reference transfer for an isolated, shared left-hand box motif.

Printed glyphs identify comparable slots. The transferred pixels come only
from the user's one handwritten reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize


@dataclass(frozen=True)
class LeftSlot:
    start: tuple[float, float]
    extent: tuple[float, float]


@dataclass(frozen=True)
class PrintedPart:
    slot: LeftSlot
    cut: float
    axis: np.ndarray
    distance: np.ndarray
    holes: int
    stroke_contact: float


def _bbox(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    coordinates = np.argwhere(mask)
    return (coordinates.min(0), coordinates.max(0)+1) if coordinates.size else None


def left_box_slot(form_ink: np.ndarray) -> LeftSlot | None:
    """Find a single tall, narrow left-side cavity in a printed glyph raster."""
    mask = form_ink > .43
    outer = _bbox(mask)
    if outer is None:
        return None
    lo, hi = outer
    shape = hi-lo
    holes, count = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    matches = []
    for index in range(1, count+1):
        a, b = _bbox(holes == index)
        start, extent = (a-lo)/shape, (b-a)/shape
        if (.29 < extent[0] < .55 and .10 < extent[1] < .24 and start[1]+extent[1] < .28
                and .06 < start[0] < .33 and start[1] < .13):
            matches.append(LeftSlot(tuple(start), tuple(extent)))
    return matches[0] if len(matches) == 1 else None


def _left_candidates(form_ink: np.ndarray) -> list[PrintedPart]:
    mask = form_ink > .43
    outer = _bbox(mask)
    if outer is None:
        return []
    lo, hi = outer
    height, width = hi-lo
    columns = mask.sum(0)
    candidates = []
    for col in range(lo[1]+int(width*.24), lo[1]+int(width*.56)):
        if columns[col] > columns[max(lo[1], col-2):col+3].min() or columns[col] > .24*height:
            continue
        left = mask[:, :col]
        bounds = _bbox(left)
        if bounds is None:
            continue
        a, b = bounds
        if np.any(b-a < (16, 11)):
            continue
        shape = Image.fromarray(left[a[0]:b[0], a[1]:b[1]].astype(np.uint8)*255)
        normalized = np.asarray(shape.resize((40, 40), Image.Resampling.BILINEAR)) > 130
        axis = skeletonize(normalized)
        if not axis.any():
            continue
        holes = ndimage.label(ndimage.binary_fill_holes(normalized) & ~normalized)[1]
        slot = LeftSlot(tuple((a-lo)/(hi-lo)), tuple((b-a)/(hi-lo)))
        candidates.append(PrintedPart(slot, (col-lo[1])/width, axis,
                                      ndimage.distance_transform_edt(~axis), holes, columns[col]/height))
    return candidates


def _matching_outline(source: np.ndarray, target: np.ndarray) -> tuple[LeftSlot, LeftSlot] | None:
    """Match printed left-part outlines without using a character table."""
    best, pair = 1.42, None
    targets = _left_candidates(target)
    for a in _left_candidates(source):
        for b in targets:
            if a.holes != b.holes or abs(a.cut-b.cut) > .20:
                continue
            distance = (a.distance[b.axis].mean()+b.distance[a.axis].mean())/2
            score = distance+.25*(a.stroke_contact+b.stroke_contact)
            if score < best:
                best, pair = score, (a.slot, b.slot)
    return pair


def _isolated_left(ink: np.ndarray, slot: LeftSlot
                   ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray] | None:
    """Require an actual gap, even when the printed slot suggests a split."""
    mask = ink >= .5
    outer = _bbox(mask)
    if outer is None:
        return None
    lo, hi = outer
    size = hi-lo
    xmin, xmax = (lo[1]+size[1]*np.array([.29, .53])).astype(int)
    ink_per_column = mask.sum(0)
    x = min(range(xmin, xmax+1), key=lambda pos: ink_per_column[pos]+.13*abs(pos-(xmin+xmax)/2))
    if ink_per_column[x] or mask[:, x+1:].sum() < mask[:, :x].sum():
        return None
    bounds = _bbox(mask[:, :x])
    if bounds is None:
        return None
    a, b = bounds
    if np.any(b-a < 4):
        return None
    center = ((a+b)/2-lo)/size
    if abs(center[0]-(slot.start[0]+slot.extent[0]/2)) > .32 or b[0]-a[0] > .82*size[0]:
        return None
    return x, a, b, size


def scan_ink(reference: Image.Image) -> np.ndarray:
    """Convert a reference crop to ink probabilities while normalizing scanner contrast."""
    ink = 1-np.asarray(reference.convert("L"), dtype=np.float32)/255
    return np.clip((ink-.025)/max(.22, float(np.quantile(ink, .992))-.025), 0, 1)


def transplant_left_box(reference: np.ndarray, source_form: np.ndarray, draft: Image.Image,
                        target_form: np.ndarray) -> Image.Image | None:
    """Swap an isolated matching box motif, leaving all pixels to its right intact."""
    source_slot, target_slot = left_box_slot(source_form), left_box_slot(target_form)
    if source_slot is None or target_slot is None:
        return None
    if np.linalg.norm(np.asarray(source_slot.extent)-target_slot.extent) > .13:
        return None
    return _transplant(reference, draft, source_slot, target_slot)


def transplant_shared_left(reference: np.ndarray, source_form: np.ndarray, draft: Image.Image,
                           target_form: np.ndarray) -> tuple[Image.Image | None, str | None]:
    """Use a box match or a stricter normalized printed-outline match."""
    patch = transplant_left_box(reference, source_form, draft, target_form)
    if patch is not None:
        return patch, "left_box"
    pair = _matching_outline(source_form, target_form)
    if pair is None:
        return None, None
    patch = _transplant(reference, draft, *pair)
    return patch, "left_outline" if patch is not None else None


def _transplant(reference: np.ndarray, draft: Image.Image, source_slot: LeftSlot, target_slot: LeftSlot
                ) -> Image.Image | None:
    draft_ink = 1-np.asarray(draft.convert("L"), dtype=np.float32)/255
    source = _isolated_left(reference, source_slot)
    target = _isolated_left(draft_ink, target_slot)
    if source is None or target is None:
        return None
    _, src_lo, src_hi, src_outer = source
    cut, dst_lo, dst_hi, dst_outer = target
    source_ink = reference[src_lo[0]:src_hi[0], src_lo[1]:src_hi[1]]
    # Keep the actual written form, including an open loop. Retain the
    # target draft's position and mix its extent with the author's proportions.
    fit = (src_hi-src_lo)*dst_outer/src_outer
    size = np.maximum(3, np.rint(.68*fit+.32*(dst_hi-dst_lo)).astype(int))
    size[1] = min(size[1], cut-dst_lo[1])
    if size[1] < 3:
        return None
    yx = np.rint((dst_lo+dst_hi-size)/2).astype(int)
    yx[1] = min(yx[1], cut-size[1])
    yx = np.maximum(0, np.minimum(np.array(draft_ink.shape)-size, yx))
    y, x = yx
    height, width = size
    patch = Image.fromarray(np.rint((1-source_ink)*255).astype(np.uint8))
    patch = patch.resize((width, height), Image.Resampling.LANCZOS)
    output = draft.convert("L").copy()
    output.paste(255, (0, 0, cut, output.height))
    output.paste(patch, (int(x), int(y)))
    return output
