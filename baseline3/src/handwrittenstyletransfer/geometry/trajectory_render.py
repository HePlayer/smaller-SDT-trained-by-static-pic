"""Rasterize generated paths using pen width and tone measured on the reference."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from .skeleton import EncodingConfig, prepare_canvas, sequence_paths


def reference_pen(reference, encoding: EncodingConfig, size: int) -> tuple[float, int]:
    """Return stroke width in output pixels and a representative core gray level."""
    gray, mask = prepare_canvas(reference, encoding)
    axis = skeletonize(mask)
    radius = distance_transform_edt(mask)[axis]
    width = np.clip(2*np.median(radius)-0.5, 1, encoding.canvas_size/12)
    tone = np.quantile(np.asarray(gray)[axis], 0.35)
    return max(.75, float(width)*size/encoding.canvas_size), int(tone)


def render_ink(sequence: np.ndarray, size: int, width: float, gray: int, *,
               point_widths: np.ndarray | None = None) -> Image.Image:
    """Round joins and lightly taper ends; interpolate only inside the same pen-down path."""
    scale = 4
    canvas = Image.new("L", (size*scale, size*scale), 255)
    draw = ImageDraw.Draw(canvas)
    paths = sequence_paths(sequence)
    offset = 0
    if point_widths is not None:
        point_widths = np.asarray(point_widths, dtype=float)
        if (point_widths.shape != (sum(map(len, paths)),) or
                not np.isfinite(point_widths).all() or (point_widths <= 0).any()):
            raise ValueError("point_widths must provide a finite positive width for each geometric point")
    for path in paths:
        p = ((path+1)*(size-1)/2 + .5)*scale
        widths = width if point_widths is None else point_widths[offset:offset+len(path)]
        offset += len(path)
        # One corner-cutting pass preserves endpoints and bounds rounding by 1 output px.
        if len(p) > 2:
            sides = np.diff(p, axis=0)
            lengths = np.linalg.norm(sides, axis=1, keepdims=True)
            fraction = np.minimum(.20, scale/np.maximum(lengths, 1e-6))
            inset = sides*fraction
            if point_widths is not None:
                step = np.diff(widths)*fraction[:,0]
                widths = np.r_[widths[0], np.stack((widths[1:-1]-step[:-1], widths[1:-1]+step[1:]), 1).ravel(),
                               widths[-1]]
            p = np.vstack([p[0], np.stack([p[1:-1]-inset[:-1], p[1:-1]+inset[1:]], 1)
                           .reshape(-1, 2), p[-1]])
        arc = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        taper = .78+.22*np.minimum(1., np.minimum(arc, arc[-1]-arc)/(scale*width*1.6))
        radii = .5*widths*scale*taper
        for i, ((x,y),radius) in enumerate(zip(p, radii)):
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=gray)
            if i:
                delta = p[i]-p[i-1]
                normal = np.array([-delta[1], delta[0]]) / max(np.linalg.norm(delta), 1e-8)
                ring = [p[i-1]+normal*radii[i-1], p[i]+normal*radius,
                        p[i]-normal*radius, p[i-1]-normal*radii[i-1]]
                draw.polygon([tuple(v) for v in ring], fill=gray)
    return canvas.resize((size, size), Image.Resampling.LANCZOS)
