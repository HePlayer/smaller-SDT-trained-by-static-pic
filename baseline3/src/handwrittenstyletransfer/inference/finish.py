"""Thin and sharpen raster ink while checking the original stroke geometry."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize

from .guide_render import _same_regions, _sharpen_coverage
from ..geometry.ink_shape import PenProfile, centerline_distance, describe_ink, normalized_ink_trace, stroke_stats


def _coverage(image: Image.Image) -> np.ndarray:
    return 1.-np.asarray(image,dtype=np.float32)/255.


def _pixel_image(ink: np.ndarray) -> Image.Image:
    return Image.fromarray(np.rint(255.*(1.-ink.clip(0.,1.))).astype(np.uint8))


def finish_raster_ink(image: Image.Image, width_hint: float, *, preserve_trace: bool = True) -> tuple[Image.Image, dict]:
    """Contract thick edges on native pixels, preserving visible components and holes."""
    gray = image.convert("L")
    baseline = _coverage(gray)
    peak = max(.30,float(np.quantile(baseline,.992)))
    thresholds = (.44*peak,.50,.575*peak)
    mask = baseline>=max(.12,.50*peak)
    raw_stats = stroke_stats(baseline)
    _, original_axis = describe_ink(baseline)
    if not mask.any() or not original_axis.any():
        return image, dict(applied=False,displacement_px=0.,trace_distance=0.)
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    signed = inside-outside
    normal = np.stack(np.gradient(ndimage.gaussian_filter(signed,.95)))
    normal /= np.linalg.norm(normal,axis=0,keepdims=True).clip(.08)
    footprint = ndimage.maximum_filter(inside,size=9)
    desired = max(2.5, min(3.4, float(width_hint)))
    # Narrow only the edges of locally wide strokes. Fine endings and junctions keep
    # their ink where the width already matches the reference.
    contraction = np.clip(.64*(footprint-.5*(desired+.7)),0.,1.55)
    # Remove the normal displacement at narrow ink and at the center of thick ink.
    envelope = ((3.0-np.abs(signed))/2.25).clip(0.,1.)
    locations = np.indices(baseline.shape,dtype=np.float32)
    pure_edge = .82*normal*envelope[None]*contraction[None]
    shade = int(round(255*(1.-peak)))
    best = None
    for amount in (1.,.8,.62,.45,.28,0.):
        warped = (ndimage.map_coordinates(baseline, locations-amount*pure_edge,order=3,mode='constant')
                  if amount else baseline)
        output = _sharpen_coverage(_pixel_image(warped),shade)
        after = _coverage(output)
        if not all(_same_regions(baseline>=cutoff,after>=cutoff) for cutoff in thresholds):
            continue
        _,axis = describe_ink(after)
        if not axis.any():
            continue
        movement = centerline_distance(axis,original_axis)
        if movement > (0. if preserve_trace else .18):
            continue
        stats = stroke_stats(after)
        if stats['edge_contrast']+1.e-6<raw_stats['edge_contrast'] or stats['width_px']>raw_stats['width_px']+1.e-6:
            continue
        if best is None or (stats['width_px'],-stats['edge_contrast'])<best[0]:
            best = ((stats['width_px'],-stats['edge_contrast']),output,amount,movement)
    if best is None or best[1].tobytes()==gray.tobytes():
        return image, dict(applied=False,displacement_px=0.,trace_distance=0.)
    _, finished, amount, movement = best
    return finished, dict(applied=True,displacement_px=float(amount*np.max(np.linalg.norm(pure_edge,axis=0))),
                          trace_distance=movement)


def _edge_ribbons(mask, native_trace, distance, nearest, desired, limits):
    depth = ndimage.distance_transform_edt(mask)
    thickness = depth[tuple(nearest)]
    y0,x0,y1,x1 = limits
    eligible = mask & ~native_trace & (depth<=1.42) & (distance>=np.maximum(1.42,desired*.45))
    eligible &= thickness>=.5*desired+.55
    eligible[[y0,y1],:] = False
    eligible[:,[x0,x1]] = False
    return np.argwhere(eligible)


def _contains_original_trace(ink, axis):
    proposed = ink>=max(.11,.5*float(np.quantile(ink,.992)))
    return np.array_equal(normalized_ink_trace(proposed),axis)


def peel_raster_ink(image: Image.Image, width_hint: float | PenProfile) -> tuple[Image.Image, dict]:
    """Reduce wide stroke margins in small groups that each preserve the measured shape."""
    gray = image.convert("L")
    original = _coverage(gray)
    peak = max(.30,float(np.quantile(original,.992)))
    cutoff = max(.11,.50*float(np.quantile(original,.992)))
    mask = original>=cutoff
    axis = normalized_ink_trace(mask)
    trace = skeletonize(mask)
    if not axis.any() or not trace.any():
        return image,dict(applied=False,peeled_pixels=0,trace_distance=0.)
    distance,nearest = ndimage.distance_transform_edt(~trace,return_indices=True)
    points = np.argwhere(mask)
    y0,x0 = points.min(0)
    y1,x1 = points.max(0)
    if isinstance(width_hint, PenProfile):
        nominal = max(2.5,min(3.4,width_hint.width))
        profile = np.full(mask.shape,nominal)
        profile[trace] = nominal*width_hint.widths_at(trace)/width_hint.width
        desired = profile[tuple(nearest)]
    else:
        desired = max(2.5,min(3.4,width_hint))
    thresholds = (.44*peak,.50,.575*peak)
    baselines = [original>=threshold for threshold in thresholds]
    current = original.copy()

    def preserve(proposed):
        if not _contains_original_trace(proposed,axis):
            return False
        return all(_same_regions(previous,proposed>=threshold)
                   for previous,threshold in zip(baselines,thresholds,strict=True))

    for _ in range(2):
        margin = _edge_ribbons(current>=cutoff,trace,distance,nearest,desired,(y0,x0,y1,x1))
        if not len(margin):
            break
        y,x = margin.T
        location = nearest[:,y,x].T
        # Pixels sharing a short piece of the medial trace are tried together so
        # that both sides of a stroke can contract without moving its center.
        for size in (12,6,3,1):
            _, group = np.unique(location//size,axis=0,return_inverse=True)
            for label in np.unique(group):
                row,col = margin[group==label].T
                old = current[row,col].copy()
                active = old>=cutoff
                if not active.any():
                    continue
                current[row,col] = np.minimum(old,.23*peak)
                if not preserve(current):
                    current[row,col] = old
        if np.array_equal(current>=cutoff,mask):
            break
    shade = int(round(255*(1.-peak)))
    options = []
    for values in (current,original):
        toned = _pixel_image(values)
        for _ in range(3):
            toned = _sharpen_coverage(toned,shade)
            options.append(toned)
    baseline = stroke_stats(original)
    feasible = []
    for option in options:
        ink = _coverage(option)
        if not preserve(ink):
            continue
        stats = stroke_stats(ink)
        if stats['edge_contrast']+1.e-6>=baseline['edge_contrast'] and stats['width_px']<=baseline['width_px']+1.e-6:
            feasible.append((stats['width_px'],-stats['edge_contrast'],option))
    if not feasible:
        return image,dict(applied=False,peeled_pixels=0,trace_distance=0.)
    _,_,result = min(feasible,key=lambda item:item[:2])
    pixels = int(np.count_nonzero(mask&(_coverage(result)<cutoff)))
    return result,dict(applied=result.tobytes()!=gray.tobytes(),peeled_pixels=pixels,trace_distance=0.)
