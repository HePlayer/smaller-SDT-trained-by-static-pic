"""Differentiable ink coverage for a sequence of predicted pen points."""

import torch
from torch.nn import functional as F


def soft_ink(points: torch.Tensor, down: torch.Tensor, valid: torch.Tensor,
             size: int, radius: float) -> torch.Tensor:
    """Rasterize xy points and weight each connection by pen-down probability."""
    axis = torch.arange(size, device=points.device, dtype=points.dtype)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((x, y), dim=-1).flatten(0, 1)
    points = (points + 1) * (.5 * (size - 1))
    to_pixel = grid - points[:, :, None]
    point_distance = to_pixel.square().sum(-1).clamp_min(1e-6).sqrt()
    dots = torch.sigmoid((radius - point_distance) / .45) * valid[:, :, None]

    direction = points[:, 1:] - points[:, :-1]
    offset = to_pixel[:, :-1]
    along = (offset * direction[:, :, None]).sum(-1)
    along = (along / direction.square().sum(-1).clamp_min(1e-6)[:, :, None]).clamp(0, 1)
    distance = (offset - along[..., None] * direction[:, :, None]).square().sum(-1)
    distance = distance.clamp_min(1e-6).sqrt()
    links = valid[:, :-1] & valid[:, 1:]
    lines = torch.sigmoid((radius - distance) / .45) * (down[:, :-1] * links)[:, :, None]
    coverage = torch.cat((dots, lines), dim=1).amax(1)
    return coverage.reshape(-1, 1, size, size)


def ink_reconstruction(prediction: torch.Tensor, target: torch.Tensor,
                       region: torch.Tensor | None = None) -> torch.Tensor:
    """Weight foreground pixels and reward overlap with the observed ink."""
    local = F.binary_cross_entropy(prediction.clamp(1e-6, 1 - 1e-6), target, reduction="none")
    dims = (1, 2, 3)
    overlap = prediction * target
    mass = prediction.square() + target.square()
    local = local * (1 + 4 * target)
    if region is None:
        weighted = local.mean()
    else:
        weighted = ((local * region).sum(dims) / region.sum(dims).clamp_min(1)).mean()
        overlap = overlap * region
        mass = mass * region
    overlap = overlap.sum(dims)
    mass = mass.sum(dims)
    dice = 1 - ((2 * overlap + 1e-5) / (mass + 1e-5)).mean()
    return weighted + .7 * dice


def rollout_reconstruction(window: tuple, logits: torch.Tensor, mx: torch.Tensor, my: torch.Tensor,
                           pen: torch.Tensor, clean: torch.Tensor, valid: torch.Tensor,
                           target_ink: torch.Tensor, size: int, radius: float) -> torch.Tensor:
    """Repair the generated window against real ink while holding the outside strokes fixed."""
    rows, offset, prefix, components = window
    end = prefix.shape[1]
    chosen = slice(offset, end)
    probability = logits[rows, chosen].softmax(-1)
    greedy = F.one_hot(components, probability.shape[-1]).to(probability.dtype)
    selection = greedy + (probability - probability.detach())
    means = torch.stack((mx[rows, chosen], my[rows, chosen]), dim=-1)
    delta = (selection[..., None] * means).sum(-2)
    # Use the displacements that actually entered the decoder, with a gradient
    # through its predictions under those generated prefixes.
    delta = prefix[:, chosen, :2] + (delta - delta.detach())
    origin = prefix[:, :offset, :2].sum(1, keepdim=True)
    points = origin + delta.cumsum(1)
    down = pen[rows, chosen, :2].softmax(-1)[..., 0]

    # Only the incoming edge uses a fixed anchor. The artificial seam from the
    # predicted window back to the clean suffix must never draw an edge.
    lower = max(0, offset - 1)
    if offset:
        points = torch.cat((origin, points), dim=1)
        down = torch.cat((prefix[:, lower:offset, 2], down), dim=1)
    local_valid = valid[rows, lower:end]
    predicted = soft_ink(points, down, local_valid, size, radius)
    with torch.no_grad():
        truth = clean[rows, :, :2].float().cumsum(1)
        reference_down = clean[rows, :, 2]
        expected = soft_ink(truth[:, lower:end], reference_down[:, lower:end], local_valid, size, radius)
        context_valid = valid[rows].clone()
        context_valid[:, chosen] = False
        context = soft_ink(truth, reference_down, context_valid, size, radius)
        region = F.max_pool2d(torch.maximum(predicted.detach(), expected), 5, stride=1, padding=2)
    return ink_reconstruction(torch.maximum(context, predicted), target_ink[rows], region)
