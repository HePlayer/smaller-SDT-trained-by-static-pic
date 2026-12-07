"""Ink geometry supervision and a raster renderer that estimates width from a reference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.draw import line as pixel_line
from skimage.morphology import skeletonize
from torch.nn import functional as F

from ..models.raster import load_ink, normalize_ink, soft_centerline


SHAPE_SIDE = 48
SHAPE_FEATURE_SIDE = 24


def normalized_ink_trace(mask: np.ndarray) -> np.ndarray:
    """Measure the glyph trace in its bounding box, on the standard shape canvas."""
    points = np.argwhere(mask)
    side = SHAPE_SIDE
    if len(points) < 6:
        return np.zeros((side, side), bool)
    (y0, x0), (y1, x1) = points.min(0), points.max(0)+1
    crop = Image.fromarray(np.uint8(mask[y0:y1, x0:x1])*255)
    fitted = np.zeros((side, side), bool)
    fitted[4:-4, 4:-4] = np.asarray(crop.resize((side-8, side-8), Image.Resampling.BILINEAR)) >= 105
    return skeletonize(fitted)


def describe_ink(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Describe normalized glyph geometry without assigning a temporal stroke order."""
    mask = ink >= max(.11, .5*float(np.quantile(ink, .992)))
    axis = normalized_ink_trace(mask)
    feature_side = SHAPE_FEATURE_SIDE
    if mask.sum() < 6:
        return np.full(feature_side**2, np.nan, dtype=np.float32), axis
    distances = ndimage.distance_transform_edt(~axis)
    evidence = np.exp(-(distances/2.15)**2/2)
    compact = evidence.reshape(feature_side, 2, feature_side, 2).mean((1, 3))
    return compact.ravel().astype(np.float32), axis


def clean_remote_specks(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mask tiny faraway marks on a 128 px ink raster without removing nearby dots."""
    mask = ink >= max(.11, .5*float(np.quantile(ink, .992)))
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), bool))
    areas = np.bincount(labels.ravel(), minlength=count+1)
    body = (areas[labels] >= 5) & (labels > 0)
    noise = np.zeros_like(mask)
    points = np.argwhere(body)
    if len(points) < 12:
        return ink, noise
    extent = np.linalg.norm(np.ptp(points, axis=0))
    distance = ndimage.distance_transform_edt(~body)
    for index in np.flatnonzero((areas >= 1) & (areas <= 3)):
        if index == 0:
            continue
        pixels = labels == index
        if float(distance[pixels].min()) >= max(8., .14*extent):
            noise |= pixels
    if not noise.any():
        return ink, noise
    fringe = ndimage.binary_dilation(noise, iterations=2)
    return np.where(fringe, 0., ink), noise


def centerline_distance(source: np.ndarray, target: np.ndarray) -> float:
    """Symmetric mean distance between two observed foreground traces."""
    if not source.any() or not target.any():
        return float(source.shape[0])
    return float((ndimage.distance_transform_edt(~source)[target].mean()
                  + ndimage.distance_transform_edt(~target)[source].mean()) / 2)


def edge_contrast(ink: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Measure adjacent ink differences across the half-coverage contour."""
    if mask is None:
        mask = ink >= .5
    jumps = []
    for direction in (0, 1):
        boundary = np.diff(mask, axis=direction)
        jumps.extend(np.abs(np.diff(ink, axis=direction))[boundary])
    return float(np.mean(jumps)) if jumps else 0.


def stroke_stats(ink: np.ndarray) -> dict[str, float]:
    """Measure visible pen width and edge contrast on an ink raster in [0, 1]."""
    mask = ink >= .5
    center = skeletonize(mask)
    radius = ndimage.distance_transform_edt(mask)[center]
    return {"width_px": float(np.median(2*radius-.7)) if radius.size else 0.,
            "edge_contrast": edge_contrast(ink, mask)}


def _reference_mask(ink: np.ndarray) -> np.ndarray:
    black = max(.12, float(np.quantile(ink, .992))*.50)
    return ink >= black


def fitted_reference_width(reference: str | Path, size: int = 128) -> float:
    """Estimate median pen width in native output pixels."""
    mask = _reference_mask(load_ink(reference, size).astype(np.float32)/255)
    center = skeletonize(mask)
    if not center.any():
        return 2.5
    width = 2*np.median(ndimage.distance_transform_edt(mask)[center])-.7
    return float(np.clip(width, 1.5, size/13))


def centerline_direction(center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return [cos(2θ), sin(2θ)] and an orientation confidence on centerline pixels."""
    # The doubled angle represents a direction without imposing a stroke order.
    y, x = np.indices(center.shape, dtype=np.float64)
    mass = ndimage.gaussian_filter(center.astype(np.float64), 1.9)[center].clip(1e-9)

    def local_mean(values: np.ndarray) -> np.ndarray:
        return ndimage.gaussian_filter(values*center, 1.9)[center]/mass

    mx, my = local_mean(x), local_mean(y)
    xx = np.maximum(0., local_mean(x*x)-mx*mx)
    yy = np.maximum(0., local_mean(y*y)-my*my)
    xy = local_mean(x*y)-mx*my
    vector = np.stack((xx-yy, 2*xy), axis=1)
    length = np.linalg.norm(vector, axis=1)
    confidence = (length/np.maximum(xx+yy, 1e-6)).clip(0, 1)
    return vector/np.maximum(length[:, None], 1e-6), confidence


def link_preference(reference: str | Path, standard: str | Path, size: int = 128) -> float:
    """Estimate visible linking in a known reference relative to the same printed glyph."""
    def analyze(path: str | Path) -> tuple[int, int]:
        foreground = _reference_mask(load_ink(path, size).astype(np.float32)/255)
        axis = skeletonize(foreground)
        degree = ndimage.convolve(axis.astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
                                  mode="constant")-axis
        tips = int((axis & (degree == 1)).sum())
        _, components = ndimage.label(foreground, structure=np.ones((3, 3)))
        return tips, components
    actual_tips, actual_components = analyze(reference)
    standard_tips, standard_components = analyze(standard)
    tip_change = (standard_tips-actual_tips)/max(standard_tips, 3)
    component_change = (standard_components-actual_components)/max(standard_components, 2)
    return float(np.clip(.75*tip_change+.25*component_change, -.5, .5))


def recover_weak_links(mask: np.ndarray, ink: np.ndarray, ridge: np.ndarray,
                       strength: float) -> tuple[np.ndarray, int]:
    """Join separate pen ends where the generator already predicts a faint continuation."""
    if strength < .06:
        return mask, 0
    axis = skeletonize(mask)
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    degree = ndimage.convolve(axis.astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
                              mode="constant")-axis
    points = np.argwhere(axis & (degree == 1))
    if len(points) < 2:
        return mask, 0
    # Vectors point out of each pen end. Compare directions only for locally
    # supported, nearby endpoints to avoid shortcuts between legitimate strokes.
    tips = []
    for endpoint in points:
        y, x = endpoint
        yl, xl = max(0, y-4), max(0, x-4)
        box = axis[yl:y+5, xl:x+5] & (labels[yl:y+5, xl:x+5] == labels[y, x])
        inside = np.argwhere(box)+[yl, xl]
        inward = endpoint-inside.mean(0)
        tips.append(inward/max(float(np.linalg.norm(inward)), 1e-6))
    max_gap = 5.0+4*strength
    min_ink = .45-.36*strength
    candidates = []
    for i, first in enumerate(points):
        for j in range(i+1, len(points)):
            second = points[j]
            if labels[tuple(first)] == labels[tuple(second)]:
                continue
            delta = second-first
            length = np.linalg.norm(delta)
            if not 2 <= length <= max_gap:
                continue
            direct = delta/length
            if tips[i]@direct < .65 or tips[j]@(-direct) < .65:
                continue
            rows, columns = pixel_line(*first, *second)
            traversed = labels[rows, columns]
            if ((traversed != 0) & (traversed != labels[tuple(first)])
                    & (traversed != labels[tuple(second)])).any():
                continue
            outside = ~mask[rows, columns]
            if not outside.any():
                continue
            local = .7*ink[rows, columns][outside]+.3*ridge[rows, columns][outside]
            if local.mean() >= min_ink and local.min() >= .19:
                candidates.append((float(local.mean()), i, j, rows, columns))
    output = mask.copy()
    used = set()
    links = 0
    for _, i, j, rows, columns in sorted(candidates, key=lambda candidate: -candidate[0]):
        if i not in used and j not in used:
            output[rows, columns] = True
            used.update((i, j))
            links += 1
    return output, links


@dataclass(frozen=True)
class PenProfile:
    width: float
    direction: tuple[float, float]
    darkness: float

    def widths(self, directions: np.ndarray, confidence: np.ndarray) -> np.ndarray:
        change = confidence*(directions@self.direction)
        return self.width*np.clip(1+change, .7, 1.3)

    def widths_at(self, center: np.ndarray) -> np.ndarray:
        return self.widths(*centerline_direction(center))


def fitted_pen_profile(reference: str | Path, size: int = 128) -> PenProfile:
    """Estimate pen width by direction and ink darkness from one scanned glyph."""
    ink = load_ink(reference, size).astype(np.float32)/255
    return pen_profile_from_ink(ink)


def pen_profile_from_ink(ink: np.ndarray) -> PenProfile:
    """Estimate directional thickness on a normalized grayscale ink array."""
    mask = _reference_mask(ink)
    center = skeletonize(mask)
    if not center.any():
        return PenProfile(2.5, (0., 0.), 1.)
    local = 2*ndimage.distance_transform_edt(mask)[center]-.7
    width = float(np.clip(np.median(local), 1.5, max(1.5,min(ink.shape)/13)))
    direction, confidence = centerline_direction(center)
    useful = confidence > .45
    features = direction[useful]
    # Ridge regularization pulls unsupported directions toward the median width.
    weights = confidence[useful]
    residual = (local[useful]/width-1).clip(-.45, .45)
    system = (features.T*weights)@features
    slope = np.linalg.solve(system+10*np.eye(2), (features.T*weights)@residual)
    slope *= min(1., .3/max(float(np.linalg.norm(slope)), 1e-6))
    darkness = float(np.clip(np.quantile(ink[center], .75), .74, 1.))
    return PenProfile(width, (float(slope[0]), float(slope[1])), darkness)


def trim_duplicate_components(mask: np.ndarray, ink: np.ndarray, ridge: np.ndarray,
                              width: float) -> tuple[np.ndarray, int]:
    """Drop weak near-parallel fragments only when an adjacent path already covers them."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    if count < 2:
        return mask, 0
    centerlines = [skeletonize(labels == component) for component in range(1, count+1)]
    # Large decisive paths precede tiny uncertain fragments.
    order = sorted(range(count), key=lambda i: (
        int(centerlines[i].sum())*(.35+float(ridge[centerlines[i]].mean()))
        if centerlines[i].any() else 0
    ), reverse=True)
    accepted = np.zeros_like(mask)
    accepted_lines = np.zeros_like(mask)
    output = mask.copy()
    duplicates = 0
    distance = np.full(mask.shape, np.inf)
    for index in order:
        line = centerlines[index]
        if not line.any():
            continue
        nearby = (distance[line] <= max(3., width)).mean()
        coordinates = np.argwhere(line)
        extent = np.ptp(coordinates, axis=0)
        # Preserve dots and short marks, even if they are near another stroke.
        elongated = extent.max() >= 4 and extent.max() >= 2*max(1, extent.min())
        weak = float(ridge[line].mean()) < .55 and float(ink[line].mean()) < .62
        parallel = False
        if elongated and nearby > .82 and weak and accepted_lines.any():
            axis, certainty = centerline_direction(line)
            kept_axis, kept_certainty = centerline_direction(accepted_lines)
            directions = np.zeros((*mask.shape, 2), dtype=np.float64)
            quality = np.zeros(mask.shape)
            directions[accepted_lines] = kept_axis
            quality[accepted_lines] = kept_certainty
            nearest = ndimage.distance_transform_edt(~accepted_lines, return_distances=False,
                                                     return_indices=True)
            align = (axis*directions[tuple(nearest)][line]).sum(1)
            parallel = ((align > .55) & (certainty > .40) & (quality[tuple(nearest)][line] > .40)).mean() >= .70
        if parallel:
            output[labels == index+1] = False
            duplicates += 1
        else:
            accepted |= labels == index+1
            accepted_lines |= line
            distance = ndimage.distance_transform_edt(~accepted)
    return output, duplicates


def trim_weak_parallel_loops(mask: np.ndarray, ink: np.ndarray, ridge: np.ndarray
                             ) -> tuple[np.ndarray, int]:
    """Remove the low-confidence side of a very narrow accidental doubled stroke."""
    holes, count = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    if not count:
        return mask, 0
    center = skeletonize(mask)
    initial_components = ndimage.label(mask, structure=np.ones((3, 3)))[1]
    output = mask.copy()
    removed = 0
    for hole in range(1, count+1):
        coordinates = np.argwhere(holes == hole)
        if not 5 <= len(coordinates) <= 64:
            continue
        origin = coordinates.mean(0)
        _, _, axes = np.linalg.svd(coordinates-origin, full_matrices=False)
        positions = (coordinates-origin)@axes.T
        length, width = np.ptp(positions, axis=0)+1
        if width > 4.5 or length < 9 or length < 3*width:
            continue
        # The middle sides of an actual doubled line are nearly parallel, close
        # to the hole, and very unequal in ink and learned centerline support.
        pixels = np.argwhere(center)
        projected = (pixels-origin)@axes.T
        side = ((np.abs(projected[:, 0]) <= length*.47)
                & (np.abs(projected[:, 1]) <= width/2+3))
        upper = pixels[side & (projected[:, 1] > 0)]
        lower = pixels[side & (projected[:, 1] < 0)]
        if min(len(upper), len(lower)) < .64*length:
            continue
        ink_levels = np.array([ink[tuple(points.T)].mean() for points in (upper, lower)])
        ridge_levels = np.array([ridge[tuple(points.T)].mean() for points in (upper, lower)])
        weak = int((ink_levels+.45*ridge_levels).argmin())
        strong = 1-weak
        if (ink_levels[weak] > .63 or ink_levels[strong]-ink_levels[weak] < .19
                or ridge_levels[strong]-ridge_levels[weak] < .12):
            continue
        # Avoid deleting a track that carries attached strokes. Only trim
        # the middle, retaining the author/model's two original turn points.
        delete = np.zeros_like(mask)
        points = (upper, lower)[weak]
        delete[tuple(points.T)] = True
        distance = ndimage.distance_transform_edt(~delete)
        y, x = np.indices(mask.shape)
        along = (y-origin[0])*axes[0, 0]+(x-origin[1])*axes[0, 1]
        trim = (distance <= 1.65) & (np.abs(along) <= length*.46) & (ink < .69)
        proposal = output & ~trim
        if (ndimage.label(proposal, structure=np.ones((3, 3)))[1] == initial_components
                and int((output & ~proposal).sum()) >= .6*length):
            output = proposal
            removed += 1
    return output, removed


_STROKE_NEIGHBORS = tuple((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if (y, x) != (0, 0))


def _terminal_paths(axis: np.ndarray) -> Iterator[np.ndarray]:
    points = set(map(tuple, np.argwhere(axis)))
    adjacent = {p: [q for dy, dx in _STROKE_NEIGHBORS if (q := (p[0]+dy, p[1]+dx)) in points] for p in points}
    for endpoint in sorted(points):
        if len(adjacent[endpoint]) != 1:
            continue
        path = [endpoint]
        point = adjacent[endpoint][0]
        while len(adjacent[point]) == 2 and len(path) <= 32:
            previous = path[-1]
            path.append(point)
            point = next(q for q in adjacent[point] if q != previous)
        if len(adjacent[point]) > 2 and 9 <= len(path) <= 32:
            yield np.asarray(path)


def _merge_tracks(ink: np.ndarray, main: np.ndarray, spur: np.ndarray) -> np.ndarray:
    """Shift the retained stroke slightly toward the middle of the two tracks."""
    axis = np.zeros(ink.shape, dtype=bool)
    axis[tuple(main.T)] = True
    offsets = np.zeros((*ink.shape, 2))
    positions = np.arange(len(main))
    ramp = np.minimum(np.clip((positions+1)/3., 0., 1.), np.clip((len(main)-1-positions)/4., 0., 1.))
    for point, shift in zip(main, .35*(spur-main)*ramp[:, None]):
        offsets[tuple(point)] = shift
    distance, nearest = ndimage.distance_transform_edt(~axis, return_indices=True)
    movement = offsets[tuple(nearest)]*np.clip((7.-distance)/5., 0., 1.)[..., None]
    movement = ndimage.gaussian_filter(movement, (1., 1., 0.))
    grid = np.indices(ink.shape, dtype=float)-movement.transpose(2, 0, 1)
    return ndimage.map_coordinates(ink, grid, order=1)


def _fill_spur_slit(mask: np.ndarray, track: np.ndarray) -> np.ndarray:
    """Fill only a narrow hole alongside the end of a just-merged stroke."""
    direction = track[-1]-track[0]
    length = np.linalg.norm(direction)
    if length < 7:
        return mask
    direction = direction/length
    normal = direction[::-1]*[-1, 1]
    components, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    stroke = components[tuple(track[-1])]
    if not stroke:
        return mask
    holes, count = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    output = mask.copy()
    for label in range(1, count+1):
        coordinates = np.argwhere(holes == label)
        if not 5 <= len(coordinates) <= 32:
            continue
        relative = coordinates-track[-1]
        along, lateral = relative@direction, relative@normal
        if (along.min() >= 0 and along.max() <= 17 and np.abs(lateral).max() <= 5
                and np.ptp(lateral) <= 2.2 and np.ptp(along)+1 >= 2.4*(np.ptp(lateral)+1)):
            boundary = ndimage.binary_dilation(holes == label) & mask
            if np.all(components[boundary] == stroke):
                output[tuple(coordinates.T)] = True
    return output


def merge_weak_parallel_spur(mask: np.ndarray, ink: np.ndarray, ridge: np.ndarray) -> tuple[np.ndarray, int]:
    """Merge one weak terminal spur into a strongly supported nearby stroke on a 128 px raster."""
    neighborhood = np.ones((3, 3), dtype=bool)
    axis = skeletonize(mask)
    labels, count = ndimage.label(mask, structure=neighborhood)
    directions, confidence = None, None
    for path in _terminal_paths(axis):
        branch = np.zeros_like(axis)
        where = tuple(path.T)
        branch[where] = True
        rest = (axis & ~branch) & (labels == labels[where][0])
        rest_points = np.argwhere(rest)
        if not len(rest_points) or (cKDTree(rest_points).query(path[:4])[0] > 6.2).any():
            continue
        distance, nearest = ndimage.distance_transform_edt(~rest, return_indices=True)
        pair = tuple(nearest[:, where[0], where[1]])
        if directions is None:
            directions, confidence = np.zeros((*axis.shape, 2)), np.zeros(axis.shape)
            directions[axis], confidence[axis] = centerline_direction(axis)
        aligned = (directions[where]*directions[pair]).sum(1) >= .68
        use = ((distance[where] >= 2.1) & (distance[where] <= 6.2) & aligned
               & (confidence[where] > .48) & (confidence[pair] > .48))
        core = use[:-3]
        if core.mean() < .82 or not core[:4].all():
            continue
        weak, strong = ink[where][use].mean(), ink[pair][use].mean()
        if weak > .62 or strong < .66 or strong-weak < .10 or (ridge[pair]-ridge[where])[use].mean() < -.015:
            continue
        proximity = ndimage.distance_transform_edt(~branch)
        remove = mask & (proximity < distance) & (proximity <= 2.4)
        # Make this change only within the original component's neighborhood.
        fixed = ink.copy()
        fixed[~mask] = np.minimum(fixed[~mask], .49)
        fixed[remove] = .10
        track = np.stack(pair, axis=-1)
        warped = _merge_tracks(fixed, track, path) >= .50
        affected = (distance <= 8.) & (proximity <= 9.5)
        proposal = _fill_spur_slit(np.where(affected, warped, mask), track)
        updated, updated_count = ndimage.label(proposal, structure=neighborhood)
        if updated_count != count:
            continue
        retained = mask & proposal
        correspondence = np.unique(np.column_stack((labels[retained], updated[retained])), axis=0)
        unchanged_components = (len(correspondence) == count and len(np.unique(correspondence[:, 0])) == count
                                and len(np.unique(correspondence[:, 1])) == count)
        if unchanged_components and np.count_nonzero(mask & ~proposal) >= 8:
            return proposal, 1
    return mask, 0


def _soften_edge(mask: np.ndarray) -> np.ndarray:
    return ndimage.gaussian_filter(mask.astype(np.float32), .42)


def _remove_edge_pixels(mask: np.ndarray, distance: np.ndarray, axis: np.ndarray,
                        maximum_radius: np.ndarray) -> np.ndarray:
    """Narrow only outer ink, protecting the original one-pixel connectivity."""
    # Protect the pixels on the predicted axis and those in naturally narrow
    # strokes. One pass cannot erase a whole faint line.
    outside = ndimage.distance_transform_edt(mask)
    # Only wide local cross sections lose an outer pixel. The thin path through
    # a hook or bridge remains identical to the network's segmentation.
    candidate = mask & (distance > maximum_radius) & (outside <= 1.1) & ~axis
    narrowed = mask & ~candidate
    return narrowed | axis


def render_crisp(ink: np.ndarray, ridge: np.ndarray, width: float | PenProfile,
                 size: int = 128, min_ink: float = .50, linking: float = 0.,
                 merge_spurs: bool = True, *, remove_parallel_artifacts: bool = True) -> tuple[Image.Image, dict]:
    """Render the predicted paths with compact, antialiased edges."""
    def resize(values):
        return np.asarray(Image.fromarray(values.astype(np.float32)).resize(
            (size, size), Image.Resampling.BICUBIC)).clip(0, 1)
    p = resize(ink)
    detail = resize(ridge)
    # Recover the same core as the raw renderer.
    mask = p >= min_ink
    width_hint = width.width if isinstance(width, PenProfile) else width
    duplicated = loops = spurs = 0
    if remove_parallel_artifacts:
        mask, duplicated = trim_duplicate_components(mask, p, detail, width_hint)
        mask, loops = trim_weak_parallel_loops(mask, p, detail)
        if merge_spurs and size == 128 and min_ink == .50:
            mask, spurs = merge_weak_parallel_spur(mask, p, detail)
    mask, links = recover_weak_links(mask, p, detail, linking)
    center = skeletonize(mask)
    if not center.any():
        return Image.new("L", (size, size), 255), {
            "width_px": 0., "duplicate_components_removed": duplicated,
            "duplicate_loops_removed": loops,
            "duplicate_spurs_merged": spurs,
            "threshold": min_ink, "ink_pixels": 0, "weak_links_recovered": 0,
        }
    original_radius = ndimage.distance_transform_edt(mask)
    distance, nearest = ndimage.distance_transform_edt(~center, return_indices=True)
    # Ease thick regions toward the reference width. Retaining part of the
    # original radius keeps crossings and short strokes from collapsing.
    previous = np.maximum(1., original_radius)
    if isinstance(width, PenProfile):
        desired = np.maximum(1.42, .50*width.widths_at(center))
    else:
        desired = np.maximum(1.42, .50*width)
    reduction = np.zeros_like(previous)
    reduction[center] = .68*np.maximum(previous[center]-desired, 0)
    radius = (previous-reduction)[tuple(nearest)]
    fg = _remove_edge_pixels(mask, distance, center, radius)
    coverage = _soften_edge(fg)
    if isinstance(width, PenProfile):
        coverage *= width.darkness
    output = Image.fromarray(np.uint8((1-coverage)*255+.5))
    return output, {"width_px": float(2*np.median(radius[center])), "duplicate_components_removed": duplicated,
                    "duplicate_loops_removed": loops, "duplicate_spurs_merged": spurs,
                    "threshold": min_ink, "ink_pixels": int(fg.sum()), "weak_links_recovered": links}


def sharpen_geometry(logits: torch.Tensor, target: torch.Tensor, ridge: torch.Tensor,
                     line_target: torch.Tensor) -> torch.Tensor:
    """Train crisp ink and a distinct centerline using the observed target ink."""
    prediction = logits.float().sigmoid()
    edge = F.l1_loss(prediction.diff(dim=2), target.diff(dim=2))
    edge = edge + F.l1_loss(prediction.diff(dim=3), target.diff(dim=3))
    # Weight outside-ink ridges independently of thickness. Parallel ghost
    # strokes cannot hide behind a correct dominant stroke.
    support = F.max_pool2d(target, 3, stride=1, padding=1)
    stray = (soft_centerline(prediction)*(1-support)).mean()
    loss = F.binary_cross_entropy_with_logits(ridge.float(), line_target, reduction="none")
    line = (loss*(1+7*line_target)).mean()
    shape = normalize_ink(target)
    mass = ((prediction-shape).mean((2, 3))).abs().mean()
    ambiguity = (prediction*(1-prediction)).mean()
    return 1.1*line+1.7*edge+2.5*stray+1.4*mass+.45*ambiguity


def observed_centerlines(ink: torch.Tensor) -> torch.Tensor:
    """Thin real foreground in a training batch, preserving a one-pixel core."""
    masks = ink.detach().cpu().numpy()[:, 0] >= .5
    lines = np.stack([skeletonize(mask) for mask in masks])
    return torch.from_numpy(lines[:, None]).to(ink.device, dtype=torch.float32)


