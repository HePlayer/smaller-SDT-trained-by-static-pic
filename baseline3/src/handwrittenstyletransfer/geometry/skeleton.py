"""Independent static-image -> geometric pseudo-trajectory conversion.

No torch or model imports. Coordinates use x rightwards/y downwards. Sequences
have [dx, dy, down, up, end], relative to the center of a normalized [-1, 1]
canvas. A point's `up` state stops the connection TO THE NEXT point. The final
EOS is a separate zero-displacement token. These are geometric labels, not
recovered historical pen movements.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.morphology import medial_axis, skeletonize

ENCODER_VERSION = 3


@dataclass(frozen=True)
class EncodingConfig:
    method: str = "skeletonize"
    junction_policy: str = "straightest"
    canvas_size: int = 128
    threshold: str = "otsu"
    threshold_value: int = 200
    min_component_area: int = 2
    spacing: float = 2.0
    # None preserves legacy checkpoint semantics; current YAML explicitly sets 64.
    max_points: int | None = None
    max_seq_len: int = 512
    # Legacy configs remain strict; current YAML enables a measured lossy fallback.
    overflow_policy: str = "strict"  # strict | simplify
    cleanup_hole_area: int = 4
    cleanup_spur_radius_ratio: float = 1.5
    crop_to_ink: bool = False
    padding: int = 8

    def __post_init__(self):
        if self.method not in {"skeletonize", "medial_axis"}:
            raise ValueError(f"Unknown centerline method: {self.method}")
        if self.junction_policy not in {"split", "straightest"}:
            raise ValueError(f"Unknown junction policy: {self.junction_policy}")
        if self.threshold not in {"fixed", "otsu"}:
            raise ValueError("threshold must be fixed or otsu")
        if self.spacing <= 0 or self.max_seq_len < 3 or self.canvas_size < 8:
            raise ValueError("Invalid spacing, max_seq_len or canvas_size")
        if self.max_points is not None and (not isinstance(self.max_points, int) or self.max_points < 1):
            raise ValueError("max_points must be a positive integer or null")
        if self.overflow_policy not in {"strict", "simplify"}:
            raise ValueError("overflow_policy must be strict or simplify")
        if self.cleanup_hole_area < 0 or self.cleanup_spur_radius_ratio < 0:
            raise ValueError("Cleanup thresholds cannot be negative")
        if not 0 <= self.padding < self.canvas_size / 2:
            raise ValueError("padding must be less than half the canvas")
        if self.min_component_area < 1 or not 0 <= self.threshold_value <= 255:
            raise ValueError("Invalid component area or threshold")


class PointBudgetError(ValueError):
    """The endpoint/closed-loop floor cannot fit without discarding structure."""

    def __init__(self, minimum: int, budget: int, paths: int):
        self.minimum = minimum
        self.budget = budget
        self.paths = paths
        super().__init__(f"{paths} paths need at least {minimum} geometric points, above "
                         f"point budget={budget}. Cannot preserve every path endpoint/loop; "
                         "inspect fragmentation/noise or change the path extraction. "
                         "No path was dropped or truncated.")


def load_grayscale(source: str | Path | Image.Image | np.ndarray) -> Image.Image:
    if isinstance(source, Image.Image):
        image = source.convert("L")
    elif isinstance(source, np.ndarray):
        image = Image.fromarray(source.astype(np.uint8)).convert("L")
    else:
        with Image.open(source) as opened:
            image = opened.convert("L")
    a = np.asarray(image)
    border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))
    if np.median(border) < 128:
        image = Image.fromarray(255 - a)
    return image


def ink_mask(gray: np.ndarray, config: EncodingConfig) -> np.ndarray:
    if np.ptp(gray) == 0:
        return np.zeros_like(gray, dtype=bool)
    threshold = (threshold_otsu(gray) if config.threshold == "otsu"
                 else config.threshold_value)
    mask = gray <= threshold
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= config.min_component_area
    keep[0] = False
    return keep[labels]


def prepare_canvas(source: str | Path | Image.Image | np.ndarray,
                    config: EncodingConfig) -> tuple[Image.Image, np.ndarray]:
    """Preserve aspect ratio; optionally crop ink, using the same rule everywhere."""
    image = load_grayscale(source)
    if config.crop_to_ink:
        mask = ink_mask(np.asarray(image), config)
        ys, xs = np.where(mask)
        if not len(xs):
            raise ValueError("Image contains no usable ink")
        image = image.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1,
                            int(ys.max()) + 1))
        side = config.canvas_size - 2 * config.padding
    else:
        side = config.canvas_size
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    # thumbnail does not enlarge: scale explicitly for small input images.
    scale = min(side / image.width, side / image.height)
    image = image.resize((max(1, round(image.width * scale)),
                          max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (config.canvas_size, config.canvas_size), 255)
    canvas.paste(image, ((config.canvas_size - image.width) // 2,
                         (config.canvas_size - image.height) // 2))
    mask = ink_mask(np.asarray(canvas), config)
    if not mask.any():
        raise ValueError("Image contains no usable ink after preprocessing")
    return canvas, mask


def _edge(a: tuple, b: tuple) -> tuple:
    return (a, b) if a < b else (b, a)


def _pixel_graph(center: np.ndarray) -> dict[tuple, list[tuple]]:
    pixels = set(map(tuple, np.argwhere(center)))  # (y, x)
    graph = {}
    for y, x in sorted(pixels):
        neighbors = []
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                       (0, 1), (1, -1), (1, 0), (1, 1)):
            other = (y + dy, x + dx)
            if other not in pixels:
                continue
            # Avoid three-edge triangles around digital right-angle corners.
            if dy and dx and ((y + dy, x) in pixels or (y, x + dx) in pixels):
                continue
            neighbors.append(other)
        graph[(y, x)] = sorted(neighbors)
    return graph


def _paths_from_graph(graph: dict, policy: str) -> list[np.ndarray]:
    """Cover EVERY graph edge once, allowing multiple chains per component."""
    unused = {_edge(a, b) for a, neighbors in graph.items() for b in neighbors}
    paths = [np.asarray([[x, y]], dtype=np.float32)
             for (y, x), neighbors in graph.items() if not neighbors]
    while unused:
        active = {p for edge in unused for p in edge}
        remaining = {p: [q for q in graph[p] if _edge(p, q) in unused] for p in active}
        endpoints = [p for p in active if len(remaining[p]) == 1]
        start = min(endpoints or list(active), key=lambda p: (sum(p), p[0], p[1]))
        chain = [start]
        previous = None
        current = start
        while True:
            candidates = [p for p in graph[current] if _edge(current, p) in unused]
            if not candidates:
                break
            if previous is None:
                following = min(candidates)
            else:
                incoming = np.asarray(current, dtype=float) - previous
                def score(point):
                    direction = np.asarray(point, dtype=float) - current
                    cosine = float(np.dot(incoming, direction) /
                                   (np.linalg.norm(incoming) * np.linalg.norm(direction)))
                    return (-cosine, point)
                following = min(candidates, key=score)
            unused.remove(_edge(current, following))
            chain.append(following)
            previous, current = current, following
            if current == start:
                break
            if policy == "split" and len(graph[current]) != 2:
                break
        # Open-chain direction is a convention, not a true pen-start label.
        if chain[0] != chain[-1] and (sum(chain[-1]), chain[-1]) < (sum(chain[0]), chain[0]):
            chain.reverse()
        paths.append(np.asarray([(x, y) for y, x in chain], dtype=np.float32))
    paths.sort(key=lambda p: (float(p[0].sum()), float(p[0, 1]), float(p[0, 0])))
    return paths


def _path_arclength(path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    path = np.asarray(path, dtype=np.float64)
    if len(path) < 2:
        return path, np.zeros(len(path), dtype=np.float64)
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keep = np.r_[True, lengths > 1e-8]
    path = path[keep]
    if len(path) < 2:
        return path, np.zeros(len(path), dtype=np.float64)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return path, arc


def _minimum_points(paths: list[np.ndarray]) -> int:
    return sum(1 if len(path) == 1 else
               4 if np.allclose(path[0], path[-1]) else 2 for path in paths)


def _fill_tiny_holes(mask: np.ndarray, area: int) -> tuple[np.ndarray, int]:
    if area == 0:
        return mask, 0
    labels, _ = ndimage.label(~mask)  # 4-connected holes, foreground is 8-connected
    sizes = np.bincount(labels.ravel())
    keep = sizes <= area
    keep[0] = False
    border_labels = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    keep[border_labels] = False
    filled = keep[labels]
    return mask | filled, int(filled.sum())


def _prune_terminal_spurs(graph: dict, distance: np.ndarray, ratio: float) -> tuple[dict, int]:
    """Remove short endpoint-to-junction spurs, never whole standalone strokes.

    This is a geometric heuristic, not semantic stroke classification. Every
    removed pixel is counted; the original-centerline error is measured later.
    """
    if ratio == 0:
        return graph, 0
    graph = {point: set(neighbors) for point, neighbors in graph.items()}
    removed = 0
    while True:
        candidates = []
        for start in sorted(graph):
            if len(graph[start]) != 1:
                continue
            chain, prior, current, length = [start], None, start, 0.0
            while True:
                following = graph[current] - ({prior} if prior is not None else set())
                if len(following) != 1:
                    break
                point = next(iter(following))
                length += float(np.linalg.norm(np.asarray(point)-current))
                chain.append(point)
                prior, current = current, point
                if len(graph[current]) != 2:
                    break
            if len(graph[current]) >= 3 and length <= max(1.5, float(distance[current])*ratio):
                candidates.append((length, tuple(chain)))
        if not candidates:
            break
        _, chain = min(candidates)
        for point in chain[:-1]:
            for neighbor in list(graph[point]):
                graph[neighbor].remove(point)
            del graph[point]
            removed += 1
    return {point: sorted(neighbors) for point, neighbors in graph.items()}, removed


def _component_walks(graph: dict) -> tuple[list[np.ndarray], int]:
    """One covering walk per connected component; backtrack only on existing ink.

    Retracing is deliberate and reported. It changes pseudo-stroke semantics,
    but does not add a bridge between disconnected components. Arclength
    compression after this walk is lossy and audited against the original.
    """
    seen, paths, retraced = set(), [], 0
    for root in sorted(graph, key=lambda point: (sum(point), point)):
        if root in seen:
            continue
        component, pending = set(), [root]
        while pending:
            point = pending.pop()
            if point in component:
                continue
            component.add(point)
            pending.extend(graph[point])
        seen.update(component)
        remaining = {_edge(point, other) for point in component for other in graph[point]}
        stack, walk = [root], [root]
        while remaining:
            current = stack[-1]
            options = [point for point in graph[current] if _edge(current, point) in remaining]
            if options:
                point = min(options)
                remaining.remove(_edge(current, point))
                stack.append(point)
                walk.append(point)
            else:
                stack.pop()
                if not stack:
                    raise AssertionError("Connected graph walk left unvisited edges")
                walk.append(stack[-1])
                retraced += 1
        paths.append(np.asarray([(x, y) for y, x in walk], dtype=np.float32))
    return paths, retraced


def _simplify_overflow(mask: np.ndarray, config: EncodingConfig,
                       budget: int) -> tuple[list[np.ndarray], np.ndarray, dict]:
    cleaned, filled = _fill_tiny_holes(mask, config.cleanup_hole_area)
    distance = ndimage.distance_transform_edt(cleaned)
    center = _centerline(cleaned, config.method)[0]
    cleaned_graph, removed = _prune_terminal_spurs(_pixel_graph(center), distance,
                                                  config.cleanup_spur_radius_ratio)
    paths = _paths_from_graph(cleaned_graph, config.junction_policy)
    stats = {"cleanup_applied": 1, "filled_hole_pixels": filled,
             "pruned_centerline_pixels": removed, "component_walk_used": 0,
             "retraced_steps": 0, "collapsed_components": 0}
    if _minimum_points(paths) > budget:
        paths, retraced = _component_walks(cleaned_graph)
        stats.update(component_walk_used=1, retraced_steps=retraced)
    if len(paths) > budget:
        raise PointBudgetError(len(paths), budget, len(paths))
    # Last resort: retain the midpoint of the shortest disconnected strokes.
    # Nothing disappears silently: number of collapsed components and geometric
    # error are saved. This is only reached when even covering-walk endpoints
    # do not fit. With >budget components no representation can retain a point
    # for every component, so the explicit error above is necessary.
    if _minimum_points(paths) > budget:
        candidates = sorted(range(len(paths)),
            key=lambda index: (float(_path_arclength(paths[index])[1][-1]), index))
        for index in candidates:
            if len(paths[index]) == 1:
                continue
            path, arc = _path_arclength(paths[index])
            middle = np.array([[np.interp(arc[-1]/2, arc, path[:, axis]) for axis in range(2)]],
                              dtype=np.float32)
            paths[index] = middle
            stats["collapsed_components"] += 1
            if _minimum_points(paths) <= budget:
                break
    paths.sort(key=lambda path: (float(path[0].sum()), float(path[0, 1]), float(path[0, 0])))
    return paths, distance, stats


def _centerline(mask: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    if method == "skeletonize":
        return skeletonize(mask), ndimage.distance_transform_edt(mask)
    try:
        return medial_axis(mask, return_distance=True, rng=0)
    except TypeError:
        return medial_axis(mask, return_distance=True, random_state=0)


def _sample_count(path: np.ndarray, arc: np.ndarray, spacing: float) -> int:
    if len(path) < 2:
        return len(path)
    # A closed loop needs at least three distinct vertices plus its closing point.
    intervals = max(3 if np.allclose(path[0], path[-1]) else 1,
                    int(np.ceil(arc[-1] / spacing)))
    return intervals + 1


def _resample_prepared(path: np.ndarray, arc: np.ndarray, count: int) -> np.ndarray:
    if count < 2:
        return path.astype(np.float32).copy()
    positions = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(positions, arc, path[:, i]) for i in range(2)], axis=1).astype(np.float32)


def _resample_bends(path: np.ndarray, arc: np.ndarray, count: int) -> np.ndarray:
    """Use the same allocation as arc sampling while retaining larger bends."""
    if count < 3:
        return _resample_prepared(path, arc, count)
    positions = np.unique(np.r_[arc,np.linspace(0,arc[-1],count)])
    samples = np.stack([np.interp(positions,arc,path[:,i]) for i in range(2)],axis=1)
    chosen = [0,len(positions)-1]
    while len(chosen) < count:
        candidates = []
        for left,right in zip(chosen[:-1],chosen[1:]):
            if right-left < 2:
                continue
            chord = samples[right]-samples[left]
            offsets = samples[left+1:right]-samples[left]
            phase = (offsets@chord/max(1.e-8,float(chord@chord))).clip(0,1)
            error = np.linalg.norm(offsets-phase[:,None]*chord,axis=1)
            bend = int(error.argmax())
            span = positions[right]-positions[left]
            spacing_priority = .075*span
            if error[bend] >= spacing_priority:
                candidates.append((float(error[bend]), left+1+bend))
            else:
                center = positions[left]+span/2
                middle = int(np.abs(positions[left+1:right]-center).argmin())
                candidates.append((spacing_priority,left+1+middle))
        chosen.append(max(candidates,key=lambda item:item[0])[1])
        chosen.sort()
    return samples[chosen].astype(np.float32)


def _shared_vertices(prepared):
    owners = defaultdict(list)
    for i, (path, arc) in enumerate(prepared):
        for j, point in enumerate(path):
            owners[tuple(point)].append((i, arc[j]))
    return ((point, locations) for point, locations in owners.items()
            if len({i for i, _ in locations}) > 1)


def _align_nearby_junctions(prepared, sampled):
    """Align nearby uniform samples only where the source paths share an exact vertex."""
    positions = [np.linspace(0, arc[-1], len(points)) for (_, arc), points in zip(prepared, sampled)]
    proposals = []
    for point, locations in _shared_vertices(prepared):
        moves = {}
        for i, position in locations:
            arc = positions[i]
            j = int(np.abs(arc-position).argmin())
            if np.allclose(sampled[i][j], point, atol=1.e-7, rtol=0.):
                continue
            if j in (0, len(arc)-1) or abs(arc[j]-position) > min(.8, .42*(arc[1]-arc[0])):
                break
            moves[i,j] = abs(arc[j]-position)
        else:
            if moves:
                proposals.append((max(moves.values()), point, tuple(moves)))

    moved = set()
    for _, point, moves in sorted(proposals, key=lambda proposal: proposal[0]):
        if moved.isdisjoint(moves):
            for i,j in moves:
                sampled[i][j] = point
            moved.update(moves)
    return sampled


def _allocate_shape_points(prepared, counts):
    """Spend one glyph's discretionary points on shared junctions and shape error."""
    target = sum(counts)
    paths, arcs, picked = [], [], []
    for (path, arc), count in zip(prepared, counts):
        if len(path) < count:
            positions = np.unique(np.r_[arc, np.linspace(0, arc[-1], count)])
            path = np.stack([np.interp(positions, arc, axis) for axis in path.T], axis=1)
            arc = positions
        required = {0, len(path)-1}
        if len(path) >= 4 and np.allclose(path[0], path[-1]):
            first = int(np.searchsorted(arc, arc[-1]/3).clip(1, len(path)-3))
            second = int(np.searchsorted(arc, 2*arc[-1]/3).clip(first+1, len(path)-2))
            required.update((first, second))
        paths.append(path)
        arcs.append(arc)
        picked.append(required)

    used = sum(map(len, picked))
    junctions = []
    for _, locations in _shared_vertices(prepared):
        additions = {(i, int(np.searchsorted(arcs[i], position))) for i, position in locations}
        additions = sorted((i, j) for i, j in additions if j not in picked[i])
        if additions:
            priority = max(min(abs(arcs[i][j]-arcs[i][k]) for k in picked[i]) for i, j in additions)
            junctions.append((priority, additions))
    junction_budget = (target-used)//3
    for _, additions in sorted(junctions, key=lambda entry: -entry[0]):
        if len(additions) <= junction_budget:
            for i, j in additions:
                picked[i].add(j)
            used += len(additions)
            junction_budget -= len(additions)

    queue = []

    def enqueue(i, left, right):
        if right-left < 2:
            return
        path, arc = paths[i], arcs[i]
        chord = path[right]-path[left]
        inside = path[left+1:right]-path[left]
        phase = (inside@chord/max(1.e-8, float(chord@chord))).clip(0, 1)
        errors = np.linalg.norm(inside-phase[:, None]*chord, axis=1)
        bend = int(errors.argmax())
        spacing_priority = .075*(arc[right]-arc[left])
        if errors[bend] >= spacing_priority:
            priority, pivot = errors[bend], left+1+bend
        else:
            priority = spacing_priority
            pivot = left+1+int(np.abs(arc[left+1:right]-(arc[left]+arc[right])/2).argmin())
        heapq.heappush(queue, (-priority, i, left, right, pivot))

    for i, anchors in enumerate(picked):
        ordered = sorted(anchors)
        for left, right in zip(ordered, ordered[1:]):
            enqueue(i, left, right)
    while used < target and queue:
        _, i, left, right, pivot = heapq.heappop(queue)
        picked[i].add(pivot)
        used += 1
        enqueue(i, left, pivot)
        enqueue(i, pivot, right)
    return [path[sorted(anchors)].astype(np.float32) for path, anchors in zip(paths, picked)]


def resample_path(path: np.ndarray, spacing: float) -> np.ndarray:
    """Equal arc-length samples with both endpoints; retain isolated dots."""
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    path, arc = _path_arclength(path)
    return _resample_prepared(path, arc, _sample_count(path, arc, spacing))


def sample_paths_with_budget(paths: list[np.ndarray], spacing: float,
                              budget: int, *, preserve_bends: bool = False,
                              allocate_by_shape: bool = False,
                              snap_junctions: bool = False) -> tuple[list[np.ndarray], float, int]:
    """Find a shared arc spacing fitting a WHOLE-GLYPH budget, including endpoints.

    Use monotonic bisection instead of coarse 1.2x spacing jumps. Tiny paths,
    open endpoints and at least three closed-loop vertices are retained. Budget
    is an upper bound, not a request to pad short/simple glyphs to that length.
    """
    if sum((preserve_bends, allocate_by_shape, snap_junctions)) > 1:
        raise ValueError("Select one nonuniform sampling policy at a time")
    prepared = [_path_arclength(path) for path in paths]
    minimum = _minimum_points([path for path, _ in prepared])
    if minimum > budget:
        raise PointBudgetError(minimum, budget, len(paths))
    def counts(value):
        return [_sample_count(path, arc, value) for path, arc in prepared]
    effective = float(spacing)
    if sum(counts(effective)) > budget:
        lower, upper = effective, effective
        while sum(counts(upper)) > budget:
            upper *= 2
        for _ in range(40):
            middle = (lower+upper)/2
            if sum(counts(middle)) > budget:
                lower = middle
            else:
                upper = middle
        effective = upper
    allocation = counts(effective)
    if allocate_by_shape:
        sampled = _allocate_shape_points(prepared, allocation)
    else:
        resample = _resample_bends if preserve_bends else _resample_prepared
        sampled = [resample(path, arc, count) for (path, arc), count in zip(prepared, allocation)]
        if snap_junctions:
            sampled = _align_nearby_junctions(prepared, sampled)
    if sum(map(len, sampled)) > budget:
        raise AssertionError("Internal sampling error: point budget exceeded")
    return sampled, effective, minimum


def encode_image(source: str | Path | Image.Image | np.ndarray,
                  config: EncodingConfig | dict | None = None, *, preserve_bends: bool = False,
                  allocate_by_shape: bool = False, snap_junctions: bool = False) -> dict:
    config = (EncodingConfig(**config) if isinstance(config, dict) else config or
              EncodingConfig(max_points=64, max_seq_len=65, overflow_policy="simplify"))
    canvas, mask = prepare_canvas(source, config)
    center, distance = _centerline(mask, config.method)
    graph = _pixel_graph(center)
    paths = _paths_from_graph(graph, config.junction_policy)
    if not paths:
        raise ValueError("No paths found in image")
    budget = min(config.max_points if config.max_points is not None else config.max_seq_len-1,
                 config.max_seq_len-1)
    raw_paths, raw_minimum = len(paths), _minimum_points(paths)
    stats = {"cleanup_applied": 0, "filled_hole_pixels": 0, "pruned_centerline_pixels": 0,
             "component_walk_used": 0, "retraced_steps": 0, "collapsed_components": 0}
    if raw_minimum > budget and config.overflow_policy == "simplify":
        paths, distance, stats = _simplify_overflow(mask, config, budget)
    sampled, spacing, minimum = sample_paths_with_budget(paths, config.spacing, budget,
        preserve_bends=preserve_bends, allocate_by_shape=allocate_by_shape, snap_junctions=snap_junctions)
    sequences, radii = [], []
    previous = np.zeros(2, dtype=np.float32)
    for path in sampled:
        absolute = path / (config.canvas_size - 1) * 2 - 1
        for index, point in enumerate(absolute):
            delta = point - previous
            state = [0, 1, 0] if index == len(path) - 1 else [1, 0, 0]
            sequences.append([float(delta[0]), float(delta[1]), *state])
            pixel = np.rint(path[index]).astype(int)
            radii.append(float(distance[pixel[1], pixel[0]]))
            previous = point
    sequences.append([0, 0, 0, 0, 1])
    radii.append(0.0)
    result = {"sequence": np.asarray(sequences, dtype=np.float32),
            "radii": np.asarray(radii, dtype=np.float32),
            "path_lengths": np.asarray([len(path) for path in sampled], dtype=np.int32),
            "effective_spacing": np.asarray(spacing, dtype=np.float32),
            "point_budget": np.asarray(budget, dtype=np.int32),
            "minimum_required_points": np.asarray(minimum, dtype=np.int32),
            "encoder_version": np.asarray(ENCODER_VERSION, dtype=np.int32),
            "raw_path_count": np.asarray(raw_paths, dtype=np.int32),
            "raw_minimum_required_points": np.asarray(raw_minimum, dtype=np.int32),
            **{name: np.asarray(value, dtype=np.int32) for name, value in stats.items()}}
    drawn = np.asarray(render_sequence(result["sequence"], config.canvas_size, 1)) < 128
    error = ndimage.distance_transform_edt(~drawn)[center]
    result.update(centerline_recall_1_5px=np.asarray((error <= 1.5).mean(), dtype=np.float32),
                  centerline_mean_error_px=np.asarray(error.mean(), dtype=np.float32),
                  centerline_max_error_px=np.asarray(error.max(), dtype=np.float32))
    return result


def sequence_paths(sequence: np.ndarray) -> list[np.ndarray]:
    """Decode 5D tokens to normalized absolute paths without linking pen-up gaps."""
    sequence = np.asarray(sequence)
    if sequence.ndim != 2 or sequence.shape[1] != 5 or not np.isfinite(sequence).all():
        raise ValueError("Expected finite [length, 5] sequence")
    paths, current = [], []
    position = np.zeros(2, dtype=float)
    for token in sequence:
        state = int(np.argmax(token[2:]))
        if state == 2:
            break
        position += token[:2]
        current.append(position.copy())
        if state == 1:
            paths.append(np.asarray(current))
            current = []
    if current:
        paths.append(np.asarray(current))
    return paths


def _radius_span_mask(shape, first, last, first_radius, last_radius):
    """Raster footprint of linearly varying disks between two token locations."""
    radius = max(first_radius,last_radius)
    x0,y0 = np.floor(np.minimum(first,last)-radius).astype(int)
    x1,y1 = np.ceil(np.maximum(first,last)+radius).astype(int)+1
    x0,y0 = max(0,x0),max(0,y0)
    x1,y1 = min(shape[1],x1),min(shape[0],y1)
    if x0>=x1 or y0>=y1:
        return None
    y,x = np.ogrid[y0:y1,x0:x1]
    dx,dy = x-first[0],y-first[1]
    delta = last-first
    change = last_radius-first_radius
    curvature = float(delta@delta-change**2)
    if curvature>1.e-8:
        phase = np.clip((dx*delta[0]+dy*delta[1]+first_radius*change)/curvature,0.,1.)
        spread = first_radius+phase*change
        covered = (dx-phase*delta[0])**2+(dy-phase*delta[1])**2<=spread**2+1.e-8
    else:
        covered = ((dx**2+dy**2<=first_radius**2+1.e-8) |
                   ((x-last[0])**2+(y-last[1])**2<=last_radius**2+1.e-8))
    return slice(y0,y1),slice(x0,x1),covered


def _paint_radius_span(ink, first, last, first_radius, last_radius):
    footprint = _radius_span_mask(ink.shape,first,last,first_radius,last_radius)
    if footprint is not None:
        rows,cols,covered = footprint
        ink[rows,cols] |= covered


def _render_radii(paths, radii, size, source_size, raster_offsets_xy=None):
    values = np.asarray(radii,dtype=float)
    point_count = sum(map(len,paths))
    if (source_size<2 or values.ndim!=1 or len(values)<point_count
            or not np.isfinite(values).all() or (values<0.).any()):
        raise ValueError("Expected nonnegative, finite radii for every rendered point")
    shifts = None
    if raster_offsets_xy is not None:
        shifts = np.asarray(raster_offsets_xy,dtype=float)
        if shifts.ndim!=2 or shifts.shape[1]!=2 or len(shifts)<point_count or not np.isfinite(shifts).all():
            raise ValueError("Expected finite [length, 2] raster offsets")
    mask = np.zeros((size,size),dtype=bool)
    scale = (size-1)/(source_size-1)
    offset = 0
    for path in paths:
        pixels = (path+1)*.5*(size-1)
        if shifts is not None:
            pixels = pixels+shifts[offset:offset+len(path)]*scale
        radius = np.maximum(.5,values[offset:offset+len(path)]*scale)
        if len(path)==1:
            _paint_radius_span(mask,pixels[0],pixels[0],radius[0],radius[0])
        for a,b,ra,rb in zip(pixels[:-1],pixels[1:],radius[:-1],radius[1:],strict=True):
            _paint_radius_span(mask,a,b,ra,rb)
        offset += len(path)
    return Image.fromarray(255-255*mask.astype(np.uint8))


def render_sequence(sequence: np.ndarray, size: int = 128, line_width: int = 2,
                    radii: np.ndarray | None = None, source_size: int = 128,
                    raster_offsets_xy: np.ndarray | None = None) -> Image.Image:
    """Render trajectories for inspection; optional radii are ENCODER metadata.

    SDT's five-element prediction does not predict pressure/width. Inference
    therefore uses configured constant width; never use target radii there.
    """
    if size < 2 or line_width < 1:
        raise ValueError("Invalid rendering size or line width")
    paths = sequence_paths(sequence)
    if radii is not None:
        return _render_radii(paths,radii,size,source_size,raster_offsets_xy=raster_offsets_xy)
    if raster_offsets_xy is not None:
        raise ValueError("Raster offsets require radii for every rendered point")
    image = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(image)
    for path in paths:
        pixels = (path + 1) * 0.5 * (size - 1)
        if len(pixels)>1:
            draw.line([tuple(p) for p in pixels],fill=0,width=line_width)
        radius = line_width/2
        for x,y in pixels:
            draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=0)
    return image


def cache_key(path: Path, config: EncodingConfig) -> str:
    stat = path.stat()
    payload = [ENCODER_VERSION, str(path.resolve()), stat.st_size, stat.st_mtime_ns,
               asdict(config)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def encode_cached(path: str | Path, config: EncodingConfig, cache_root: str | Path) -> dict:
    path = Path(path)
    key = cache_key(path, config)
    destination = Path(cache_root) / key[:2] / (key + ".npz")
    if destination.exists():
        try:
            with np.load(destination, allow_pickle=False) as data:
                return {name: data[name] for name in data.files}
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            pass
    result = encode_image(path, config)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Unique temporary file names also support concurrent DataLoader workers.
    import os
    import uuid
    temporary = destination.with_name(f"{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **result)
        try:
            temporary.replace(destination)
        except PermissionError:
            # A Windows reader can briefly lock an already completed cache file.
            # The locally computed result is valid; another worker has published it.
            if not destination.exists():
                raise
    finally:
        temporary.unlink(missing_ok=True)
    return result
