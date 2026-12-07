"""Fit the reference-conditioned author encoder using normal and swapped pairs."""

import random

import torch
from torch.nn import functional as F

from ..models.author import AuthorMetric, contrastive_author_loss
from .corpus import Panel


def episode(panel: Panel, rng: random.Random, device: torch.device):
    writers = rng.sample(panel.writers, min(24, len(panel.writers)))
    codes = rng.sample(panel.codes, min(5, len(panel.codes)))
    images = panel.batch([panel.handwriting(w, c) for w in writers for c in codes], device)
    canonical = panel.batch([panel.printed(c) for c in codes], device).repeat(len(writers), 1, 1, 1)
    return images, canonical, writers, len(codes)


def augment_scan(reference: torch.Tensor, rng: torch.Generator, fraction: float) -> torch.Tensor:
    shape = (len(reference), 1, 1, 1)
    def sample():
        return torch.rand(shape, device=reference.device, generator=rng)
    use = sample() < fraction
    width = .31 * (2 * sample() - 1)
    exposure = .68 + .32 * sample()
    gamma = .82 + .53 * sample()
    broad = F.max_pool2d(reference, 3, stride=1, padding=1)
    narrow = -F.max_pool2d(F.pad(-reference, (1, 1, 1, 1)), 3, stride=1)
    fringe = torch.where(width >= 0, broad, narrow)
    altered = torch.lerp(reference, fringe, width.abs()).clamp(0, 1).pow(gamma) * exposure
    return torch.where(use, altered, reference)


def fit_author(panel: Panel, development: Panel, device: torch.device, steps: int, seed: int,
               pair_weight: float, scan_fraction: float) -> dict:
    model = AuthorMetric().to(device)
    classifier = torch.nn.Linear(96, len(panel.writers), bias=False).to(device)
    optimizer = torch.optim.AdamW([*model.parameters(), *classifier.parameters()], lr=.00075)
    writer_ids = {writer: i for i, writer in enumerate(panel.writers)}
    rng = random.Random(seed)
    scan_rng = torch.Generator(device=device).manual_seed(seed + 1)
    best = None
    for step in range(1, steps + 1):
        model.train()
        ink, canonical, writers, codes = episode(panel, rng, device)
        labels = torch.tensor([writer_ids[w] for w in writers], device=device).repeat_interleave(codes)
        embedding = model(augment_scan(ink, scan_rng, scan_fraction), canonical)
        score = 22 * embedding @ F.normalize(classifier.weight, dim=1).T
        grouped = embedding.reshape(len(writers), codes, -1)
        diff = grouped - grouped.roll(1, 0)
        margin = (diff * diff.roll(1, 1)).sum(-1)
        paired = .2 * F.softplus((.08 - margin) / .2).mean()
        loss = F.cross_entropy(score, labels) + .45 * contrastive_author_loss(embedding, labels) + pair_weight * paired
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step % 300 == 0 or step == steps:
            model.eval()
            with torch.inference_mode():
                vi, vf, vw, vc = episode(development, random.Random(seed + 1), device)
                z = model(vi, vf).reshape(len(vw), vc, -1)
                delta = z - z.roll(1, 0)
                accuracy = float(((delta * delta.roll(1, 1)).sum(-1) > 0).float().mean())
            print(f"Author {step}/{steps} | loss {float(loss.detach()):.4f} | paired {accuracy:.3f}", flush=True)
            if best is None or accuracy > best["paired"]:
                best = dict(format_version=1, kind="author_metric", step=step, paired=accuracy,
                            model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                            train_writers=list(panel.writers), validation_writers=list(development.writers),
                            train_codes=list(panel.codes), validation_codes=list(development.codes),
                            pair_weight=pair_weight, scan_fraction=scan_fraction)
    return best
