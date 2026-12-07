"""Select genuine same-character writing forms using a single labeled reference."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch
from torch.nn import functional as F

from ..data.dataset import character_code
from ..geometry.ink_shape import centerline_distance, clean_remote_specks, describe_ink
from ..models.raster import ink_box, load_ink, normalize_ink, remap_box, soft_centerline
from ..models.sdt import CompactSDT
from ..models.frozen_style import FrozenSDTStyle
from ..training.sdt import load_checkpoint


AUTHENTIC_RASTER_SIDE = 256
REFERENCE_SHAPE_WEIGHT = .025
REFERENCE_SHAPE_COST_LIMIT = .065
REFERENCE_SHAPE_SHORTLIST = 3


def authentic_raster_fields(paths: list[Path], boxes: torch.Tensor,
                            side: int = AUTHENTIC_RASTER_SIDE) -> tuple[np.ndarray, np.ndarray]:
    """Place authentic ink in the draft boxes without the model's 64 px bottleneck."""
    pixels = np.stack([load_ink(path, side) for path in paths])
    source = torch.as_tensor(pixels[:, None], device=boxes.device, dtype=torch.float32)/255
    aligned = remap_box(normalize_ink(source), ink_box(source))
    ridge = soft_centerline(((aligned-.34)*2+.5).clamp(0, 1))
    radius = max(1, round(side/64))
    ridge = F.max_pool2d(ridge, 2*radius+1, stride=1, padding=radius)
    ink = remap_box(aligned, boxes, restore=True)[:, 0].cpu().numpy()
    line = remap_box(ridge, boxes, restore=True)[:, 0].cpu().numpy()
    return ink, line


def observe_form(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the normalized shape and the antialiased raster for SDT features."""
    if path.is_file():
        image = clean_remote_specks(load_ink(path, 128).astype(np.float32)/255)[0]
    else:
        image = np.zeros((128, 128), np.float32)
    descriptor, axis = describe_ink(image)
    small = Image.fromarray(image).resize((64, 64), Image.Resampling.BILINEAR)
    return descriptor, axis, np.rint(np.asarray(small)*255).astype(np.uint8)


def form_features(model: FrozenSDTStyle, rasters: np.ndarray, device: torch.device) -> torch.Tensor:
    ink = torch.as_tensor(rasters[:, None], device=device).float()/255
    aligned = remap_box(normalize_ink(ink), ink_box(ink))
    return torch.cat([model(part) for part in aligned.split(128)])


def candidate_distances(axes: np.ndarray, candidates: np.ndarray, device: torch.device) -> np.ndarray:
    """Measure each observed trace against the chosen authentic traces in pixels."""
    flat = torch.tensor(axes.reshape(len(axes), -1), device=device, dtype=torch.float32)
    fields = np.stack([distance_transform_edt(~axis).ravel() for axis in axes])
    target = torch.as_tensor(fields, device=device, dtype=torch.float32)
    sizes = flat.sum(1).clamp_min(1)
    return (.5*((flat @ target[candidates].T)/sizes[:, None]
                +(target @ flat[candidates].T)/sizes[candidates])).cpu().numpy()


def medoids(distance: np.ndarray, budget: int) -> np.ndarray:
    """Greedily cover the training population with genuine glyphs as representatives."""
    closest = np.full(len(distance), np.inf)
    choices = []
    for _ in range(min(budget, distance.shape[1])):
        loss = np.minimum(closest[:, None], distance).mean(0)
        loss[choices] = np.inf
        pick = int(loss.argmin())
        choices.append(pick)
        closest = np.minimum(closest, distance[:, pick])
    return np.asarray(choices)


def standardized_distances(values: np.ndarray | torch.Tensor, training: np.ndarray,
                           device: torch.device) -> torch.Tensor:
    grid = torch.nan_to_num(torch.as_tensor(values, device=device))
    distances = torch.cdist(grid, grid[training]).square()
    return distances / distances[training].median().clamp_min(1.e-6)


def centered_kernel(distance: torch.Tensor, training: np.ndarray) -> torch.Tensor:
    kernel = (-distance/.70).exp()
    centered = kernel-kernel.mean(1, keepdim=True)
    return centered-centered[training].mean(0, keepdim=True)


class AuthenticFormSelector:
    """Use writer directions shared across glyphs to rank real handwritten candidates."""

    def __init__(self, artifact: str | Path, checkpoint: str | Path, dataset: str | Path,
                 device: torch.device, *, sdt_model: CompactSDT | None = None) -> None:
        state = load_checkpoint(artifact)
        if state.get('kind') != 'authentic_forms':
            raise ValueError('Expected an authentic handwriting form catalog')
        self.artifact = str(artifact)
        self.root = Path(dataset) / 'StyleDataset' / 'Train'
        if not self.root.is_dir():
            raise FileNotFoundError(f'Authentic handwriting candidates require {self.root}')
        self.writers = state['writers']
        if any(not w or Path(w).name != w or w in ('.', '..') for w in self.writers):
            raise ValueError('Invalid writer directory in the handwriting form catalog')
        self.basis = state['basis'].to(device)
        if self.basis.ndim != 2 or len(self.basis) != len(self.writers) or not self.basis.isfinite().all():
            raise ValueError('Invalid writer basis in the handwriting form catalog')
        self.profiles = state['targets']
        self.strength = float(state['strength'])
        self.on_demand_reference_weight = 1.
        self.budget = int(state['budget'])
        if not math.isfinite(self.strength) or self.strength < 0 or self.budget < 0:
            raise ValueError('Invalid ranking configuration in the handwriting form catalog')
        for code, profile in self.profiles.items():
            prior, contrast, writers = profile['prior'], profile['contrast'], profile['writers']
            if (code != character_code(code) or prior.ndim != 1 or writers.shape != prior.shape
                    or contrast.shape != (self.basis.shape[1], len(prior))
                    or not prior.isfinite().all() or not contrast.isfinite().all()
                    or not ((writers >= 0) & (writers < len(self.writers))).all()):
                raise ValueError(f'Invalid candidate profile for {code}')
        self.coefficient_count = self.basis.numel()+sum(profile['prior'].numel()+profile['contrast'].numel()
                                                       for profile in self.profiles.values())+1
        self.device = device
        self.supervisor = FrozenSDTStyle(checkpoint, device, loaded_model=sdt_model)
        if self.supervisor.digest != state['sdt_sha256']:
            raise ValueError('The SDT checkpoint does not match the handwriting form catalog')

    def _paths(self, code: str) -> list[Path]:
        return [self.root / writer / f'{code}.jpg' for writer in self.writers]

    def _observe(self, paths: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with ThreadPoolExecutor(max_workers=8) as executor:
            descriptors, axes, rasters = map(np.stack, zip(*executor.map(observe_form, paths)))
        return descriptors, axes, rasters

    def _reference_coordinates(self, path: Path, code: str) -> torch.Tensor | None:
        descriptors, _, rasters = self._observe([*self._paths(code), path])
        valid = np.flatnonzero(np.isfinite(descriptors[:-1, 0]))
        if len(valid) < 2 or not np.isfinite(descriptors[-1, 0]):
            return None
        shape = standardized_distances(descriptors, valid, self.device)
        sdt = form_features(self.supervisor, rasters, self.device)
        appearance = standardized_distances(sdt, valid, self.device)
        kernel = centered_kernel(.5*(shape+appearance), valid)
        ridge = kernel[valid]+.40*torch.eye(len(valid), device=self.device)
        weights = torch.linalg.solve(ridge, self.basis[valid])
        return kernel[-1] @ weights

    def _profile(self, code: str) -> dict | None:
        if code in self.profiles:
            return self.profiles[code]
        descriptor, axes, _ = self._observe(self._paths(code))
        present = np.flatnonzero(np.isfinite(descriptor[:, 0]))
        if len(present) < 2:
            return None
        shape = candidate_distances(axes[present], np.arange(len(present)), self.device)
        picks = medoids(shape, self.budget) if self.budget else np.arange(len(present))
        prior = torch.as_tensor(shape[:, picks].mean(0), device=self.device)
        contrast = torch.as_tensor(shape[:, picks], device=self.device)-prior
        return {'writers': torch.as_tensor(present[picks]), 'prior': prior,
                'contrast': self.basis[present].T @ contrast}

    def _ranked(self, code: str, coordinates: torch.Tensor):
        profile = self._profile(code)
        if profile is None:
            return
        prior = profile['prior'].to(self.device)
        contrast = profile['contrast'].to(self.device)
        weight = self.on_demand_reference_weight if code not in self.profiles else 1.
        costs = prior+weight*self.strength*(coordinates @ contrast)
        paths = self._paths(code)
        for i in costs.argsort(stable=True).tolist():
            path = paths[int(profile['writers'][i])]
            if path.is_file():
                yield path, costs[i]

    @torch.inference_mode()
    def select(self, reference: str | Path, reference_code: str, codes: list[str]) -> list[Path | None]:
        coordinates = self._reference_coordinates(Path(reference), character_code(reference_code))
        if coordinates is None:
            return [None]*len(codes)
        return [next((path for path, _ in self._ranked(code, coordinates)), None)
                for code in map(character_code, codes)]

    @torch.inference_mode()
    def reference_shape_choices(self, reference: str | Path, reference_code: str,
                                codes: list[str]) -> list[tuple[Path | None, Path | None]]:
        """Return the incumbent and a same-reference-shape choice for each requested glyph."""
        code = character_code(reference_code)
        source = Path(reference)
        coordinates = self._reference_coordinates(source, code)
        if coordinates is None:
            return [(None, None)] * len(codes)
        axis = observe_form(source)[1]

        @lru_cache(maxsize=None)
        def distance(path: Path):
            try:
                native = load_ink(path.with_name(f'{code}.jpg'), 128).astype(np.float32)/255.
            except FileNotFoundError:
                return None
            other = describe_ink(native)[1]
            return centerline_distance(other,axis) if axis.any() and other.any() else None

        choices = []
        for target in map(character_code, codes):
            ranked = self._ranked(target, coordinates)
            incumbent, incumbent_cost = next(ranked, (None,None))
            if target not in self.profiles and self.on_demand_reference_weight==0:
                choices.append((incumbent,incumbent))
                continue
            if incumbent is None or (original := distance(incumbent)) is None:
                choices.append((incumbent, incumbent))
                continue
            seed = incumbent
            score = original*REFERENCE_SHAPE_WEIGHT
            seen = 1
            for path, cost in ranked:
                increase = float(cost - incumbent_cost)
                if increase > REFERENCE_SHAPE_COST_LIMIT or seen == REFERENCE_SHAPE_SHORTLIST:
                    break
                observed = distance(path)
                if observed is None:
                    continue
                seen += 1
                revised = increase + observed*REFERENCE_SHAPE_WEIGHT
                if revised < score:
                    seed, score = path, revised
            choices.append((incumbent, seed))
        return choices
