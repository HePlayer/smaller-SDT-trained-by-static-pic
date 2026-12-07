"""Fit authentic-form medoids and a shared writer subspace from training images."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..inference.catalog import (
    candidate_distances, centered_kernel, form_features, medoids, observe_form, standardized_distances,
)
from ..models.frozen_style import FrozenSDTStyle
from .corpus import Panel


@torch.inference_mode()
def fit_catalog(panel: Panel, checkpoint, device, budget: int, rank: int, strength: float) -> dict:
    style = FrozenSDTStyle(checkpoint, device)
    count = len(panel.writers)
    agreement = torch.zeros((count, count), device=device)
    targets = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for code in panel.codes:
            paths = [panel.handwriting(w, code) for w in panel.writers]
            shape, axes, raster = map(np.stack, zip(*pool.map(observe_form, paths), strict=True))
            present = np.flatnonzero(np.isfinite(shape[:, 0]))
            if len(present) < 2:
                continue
            appearance = form_features(style, raster, device)
            geometry = standardized_distances(shape[present], np.arange(len(present)), device)
            encoded = standardized_distances(appearance[present], np.arange(len(present)), device)
            kernel = centered_kernel(.5 * (geometry + encoded), np.arange(len(present)))
            regularized = kernel + .40 * torch.eye(len(kernel), device=device)
            weights = torch.linalg.solve(regularized, kernel.T).T
            ids = torch.as_tensor(present, device=device)
            agreement[ids[:, None], ids] += weights
            distances = candidate_distances(axes[present], np.arange(len(present)), device)
            selected = medoids(distances, budget)
            prior = distances[:, selected].mean(0)
            residual = torch.zeros((count, len(selected)), device=device)
            residual[ids] = torch.as_tensor(distances[:, selected] - prior, device=device)
            targets[code] = (torch.as_tensor(present[selected]), torch.as_tensor(prior), residual)

    if not targets:
        raise ValueError("None of the catalog glyphs has two usable handwriting samples")
    _, eigenvectors = torch.linalg.eigh(.5 * (agreement + agreement.T))
    basis = eigenvectors[:, -min(rank, count):].contiguous()
    output = {code: dict(writers=writers, prior=prior, contrast=(basis.T @ residual).cpu())
              for code, (writers, prior, residual) in targets.items()}
    return dict(format_version=1, kind="authentic_forms", writers=list(panel.writers), targets=output,
                basis=basis.cpu(), budget=budget, strength=strength, sdt_sha256=style.digest)
