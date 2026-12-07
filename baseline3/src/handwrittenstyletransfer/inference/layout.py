"""Estimate a bounded canvas deformation from a one-shot reference and its reconstruction."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from skimage.morphology import skeletonize


def _ink_quantiles(image, axis):
    ink = 1 - np.asarray(image.convert("L"), dtype=np.float64) / 255
    weight = np.maximum(ink - .15 * ink.max(), 0).sum(axis=axis)
    if weight.sum() <= 1.e-6:
        raise ValueError("Reference calibration needs visible foreground")
    cumulative = (np.cumsum(weight) - .5*weight) / weight.sum()
    keep = weight > 0
    return np.interp([.04, .25, .50, .75, .96], cumulative[keep], np.flatnonzero(keep))


def _axis_map(source, observed, side, strength):
    grid = np.arange(side, dtype=float)
    center = np.median(observed-source)
    ratio = np.clip((observed[-1]-observed[0]) / max(1.,source[-1]-source[0]), .67, 1.5)
    affine = center + (ratio-1)*(source-source[2])
    residual = .65*affine + .35*(observed-source)
    unique, indices = np.unique(source, return_index=True)
    change = np.interp(grid, unique, residual[indices]).clip(-side*.15, side*.15)
    # Taper to fixed page edges. Bound the derivative so that inverse resampling is well-defined.
    change *= np.clip(np.minimum(grid,side-1-grid)/(side*.15), 0., 1.)
    scale = min(strength, .7 / max(1e-6, -np.diff(change).min()))
    return grid + scale * change


@dataclass(frozen=True)
class ReferenceLayout:
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def fit(cls, source: Image.Image, observed: Image.Image, strength: float) -> "ReferenceLayout":
        """Fit forward x/y maps in pixels using only two views of the same reference character."""
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Layout strength must be between zero and one")
        if source.size != observed.size or source.width != source.height or source.width < 8:
            raise ValueError("Reference images must share a square canvas of at least eight pixels")
        return cls(*(_axis_map(_ink_quantiles(source, axis), _ink_quantiles(observed, axis),
                               source.width, strength) for axis in (0, 1)))

    def image(self, image: Image.Image) -> Image.Image:
        side = len(self.x)
        if image.size != (side, side):
            raise ValueError("Target and reference must use the same canvas")
        grid = np.arange(side)
        if np.array_equal(self.x, grid) and np.array_equal(self.y, grid):
            return image.copy()
        y, x = np.meshgrid(np.interp(grid, self.y, grid), np.interp(grid, self.x, grid), indexing="ij")
        ink = np.asarray(image.convert("L"), dtype=np.float32)
        result = map_coordinates(ink, (y, x), order=3, mode="nearest")
        return Image.fromarray(np.rint(result.clip(0, 255)).astype(np.uint8))

    def trajectory(self, sequence: np.ndarray) -> np.ndarray:
        """Apply the same forward mapping to normalized cumulative pen coordinates."""
        side = len(self.x)
        end = np.flatnonzero(sequence[:, 4] > .5)
        length = int(end[0]) if len(end) else len(sequence)
        result = sequence.copy()
        grid = np.arange(side)
        if length == 0 or (np.array_equal(self.x, grid) and np.array_equal(self.y, grid)):
            return result
        coords = (sequence[:length,:2].astype(float).cumsum(0)+1) * ((side-1)/2)
        # Exterior points keep their original positions, just beyond the fixed edges.
        for i, mapping in enumerate((self.x,self.y)):
            coords[:, i] += np.interp(coords[:, i], grid, mapping-grid, left=0., right=0.)
        coords = coords * (2/(side-1)) - 1
        result[:length,:2] = np.diff(coords, axis=0, prepend=np.zeros((1,2)))
        return result


@dataclass(frozen=True)
class DraftRegistration:
    """Forward x/y displacement on the target canvas in pixels."""

    field: np.ndarray

    @classmethod
    def fit(cls, source: Image.Image, draft: Image.Image, strength: float, local: bool) -> "DraftRegistration":
        layout = ReferenceLayout.fit(source, draft, strength)
        side = source.width
        y, x = np.mgrid[:side, :side].astype(np.float64)
        field = np.stack((layout.x[x.astype(int)]-x, layout.y[y.astype(int)]-y))
        if local and strength:
            # Estimate residual motion from broad to narrow neighborhoods. Only
            # smooth deformation is transferred; gray levels remain the SDT output's.
            source_ink = 1 - np.asarray(layout.image(source),dtype=float)/255
            draft_ink = 1 - np.asarray(draft.convert("L"),dtype=float)/255
            delta = np.zeros_like(field)
            for blur, neighborhood in ((3., 8.), (1.6, 5.)):
                a = gaussian_filter(source_ink, blur)
                b = gaussian_filter(draft_ink, blur)
                a /= max(.15, np.quantile(a,.98))
                b /= max(.15, np.quantile(b,.98))
                gy, gx = np.gradient(b)
                coords = (y+delta[1], x+delta[0])
                gx, gy, moved = [map_coordinates(v,coords,order=1,mode="nearest") for v in (gx,gy,b)]
                residual = a-moved
                xx, xy, yy, bx, by = [gaussian_filter(v,neighborhood) for v in
                                       (gx*gx,gx*gy,gy*gy,gx*residual,gy*residual)]
                xx += .00075
                yy += .00075
                det = xx*yy-xy*xy
                delta += np.stack(((yy*bx-xy*by)/det, (xx*by-xy*bx)/det))
            delta *= np.minimum(1., (side/32) / np.maximum(1e-8,np.linalg.norm(delta,axis=0)))
            edge = np.minimum.reduce((x,y,side-1-x,side-1-y))
            delta *= np.clip(edge/8,0,1) * strength
            coords = (y+field[1], x+field[0])
            field += np.stack([map_coordinates(d,coords,order=1,mode="nearest") for d in delta])
        gradient = np.stack(np.gradient(field,axis=(1,2)))
        field *= min(1., .65 / max(1.e-8,(gradient**2).sum((0,1)).max()**.5))
        return cls(field)

    def image(self, source: Image.Image) -> Image.Image:
        side = self.field.shape[1]
        if source.size != (side,side):
            raise ValueError("Registration and image canvas sizes differ")
        if not self.field.any():
            return source.copy()
        y,x = np.mgrid[:side,:side].astype(float)
        u,v = x.copy(),y.copy()
        for _ in range(12):
            dx,dy = [map_coordinates(f,(v,u),order=1,mode="nearest") for f in self.field]
            u,v = x-dx,y-dy
        result = map_coordinates(np.asarray(source.convert("L"),dtype=float), (v,u), order=3,mode="nearest")
        return Image.fromarray(np.rint(result.clip(0,255)).astype(np.uint8))

    def trajectory(self, sequence: np.ndarray) -> np.ndarray:
        result = sequence.copy()
        ends = np.flatnonzero(sequence[:,4]>.5)
        n = int(ends[0]) if len(ends) else len(sequence)
        if n and self.field.any():
            scale = (self.field.shape[1]-1)/2
            xy = (sequence[:n,:2].astype(float).cumsum(0)+1)*scale
            delta = np.stack([map_coordinates(f,xy.T[::-1],order=1,mode="constant") for f in self.field],axis=1)
            result[:n,:2] += np.diff(delta/scale,axis=0,prepend=np.zeros((1,2)))
        return result


def match_reference_ink(image: Image.Image, reference: Image.Image, strength: float) -> Image.Image:
    """Increase subpixel stroke coverage up to the reference's apparent pen width."""
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Ink spread strength must be in [0, 1]")
    def measure(frame):
        ink = 1 - np.asarray(frame.convert("L"), dtype=float)/255
        # Integrating coverage is sensitive to faint or broken lines that a
        # median integer distance-transform width would round to one pixel.
        peak = np.quantile(ink[ink>.1], .9) if (ink>.1).any() else 1.
        core = ink >= max(.18, .45*peak)
        length = skeletonize(core).sum()
        return ink, float(np.where(ink>.06, ink/peak, 0.).sum()/max(1,length))
    ink, width = measure(image)
    _, wanted = measure(reference.resize(image.size, Image.Resampling.LANCZOS))
    fraction = strength * np.clip((wanted-width)/2, 0., .85)
    if fraction <= 1e-6:
        return image.copy()
    neighbor = maximum_filter(ink,footprint=np.array([[0,1,0],[1,1,1],[0,1,0]],bool))
    spread = ink + fraction*(neighbor-ink)
    return Image.fromarray(np.rint(255*(1-spread)).astype(np.uint8))
