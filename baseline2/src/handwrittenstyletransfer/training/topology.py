"""Differentiable supervision for visible raster topology across writer pairs."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from ..models.raster import soft_centerline


def _foreground(ink: torch.Tensor) -> torch.Tensor:
    band = ((ink.float()-.27)/.46).clamp(0., 1.)
    return band.square()*(3.-2.*band)


def _euler_number(ink: torch.Tensor) -> torch.Tensor:
    """Expected Euler number with eight-connected foreground pixels."""
    padded = F.pad(ink, (1, 1, 1, 1))
    a, b = padded[..., :-1, :-1], padded[..., :-1, 1:]
    c, d = padded[..., 1:, :-1], padded[..., 1:, 1:]
    na, nb, nc, nd = 1-a, 1-b, 1-c, 1-d
    one = a*nb*nc*nd+na*b*nc*nd+na*nb*c*nd+na*nb*nc*d
    three = na*b*c*d+a*nb*c*d+a*b*nc*d+a*b*c*nd
    diagonal = a*nb*nc*d+na*b*c*nd
    return (one-three-2*diagonal).sum(dim=(1, 2, 3))/4


def _endpoints(centerline: torch.Tensor) -> torch.Tensor:
    """Expected number of center pixels with one occupied neighbor."""
    _, _, height, width = centerline.shape
    padded = F.pad(centerline, (1, 1, 1, 1))
    none = torch.ones_like(centerline)
    one = torch.zeros_like(centerline)
    for y, x in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        adjacent = padded[..., y:y+height, x:x+width]
        one = one*(1-adjacent)+none*adjacent
        none = none*(1-adjacent)
    return (centerline*one).sum(dim=(1, 2, 3))


def topology_statistics(ink: torch.Tensor, centerline: torch.Tensor) -> torch.Tensor:
    """Measure connectivity, endpoints, and line density in aligned B×1×H×W rasters."""
    mask = _foreground(ink)
    line = _foreground(centerline)*mask
    coarse = _foreground(F.avg_pool2d(ink.float(), 2))
    density = line.sum((1, 2, 3))/min(ink.shape[-2:])
    return torch.stack((_euler_number(mask)/3, _euler_number(coarse)/3, _endpoints(line)/6, density), dim=1)


def writer_topology_loss(logits: torch.Tensor, ridge: torch.Tensor, target: torch.Tensor,
                         target_line: torch.Tensor) -> torch.Tensor:
    """Match true statistics and the differences between adjacent same-glyph writers."""
    generated = topology_statistics(logits.float().sigmoid(), ridge.float().sigmoid())
    with torch.no_grad():
        expected = topology_statistics(target, target_line)
    values = F.smooth_l1_loss(generated, expected, beta=.25)
    difference = generated[::2]-generated[1::2]
    true_difference = expected[::2]-expected[1::2]
    return values+1.5*F.smooth_l1_loss(difference, true_difference, beta=.25)


def _line_support(lines: torch.Tensor) -> torch.Tensor:
    near = F.max_pool2d(lines, 3, stride=1, padding=1)
    middle = F.max_pool2d(lines, 5, stride=1, padding=2)
    far = F.max_pool2d(lines, 9, stride=1, padding=4)
    return .58*near+.29*middle+.13*far


def _pair_difference(field: torch.Tensor) -> torch.Tensor:
    return field[::2]-field[1::2]


def reference_response_loss(logits: torch.Tensor, teacher: torch.Tensor, target: torch.Tensor,
                            paired: torch.Tensor, gain: float) -> torch.Tensor:
    """Preserve teacher responses that agree with the two real same-glyph targets."""
    prediction = F.avg_pool2d(logits.float().sigmoid(), 5, stride=1, padding=2)
    with torch.no_grad():
        actual = _pair_difference(F.avg_pool2d(target.float(), 5, stride=1, padding=2))
        observed = _pair_difference(F.avg_pool2d(teacher.float(), 5, stride=1, padding=2))
        direction = actual.sign()
        supported = (direction*observed).clamp_min(0.)
        required = torch.minimum(actual.abs(), gain*supported)
        weight = actual.abs()*(supported > .02)*paired[:, None, None, None]
    deficit = (required-direction*_pair_difference(prediction)).clamp_min(0.)
    cost = F.smooth_l1_loss(deficit, torch.zeros_like(deficit), beta=.06, reduction="none")
    return (cost*weight).sum()/weight.sum().clamp_min(1.)


def trace_pair_loss(logits: torch.Tensor, target_line: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reward a generated trace for matching its reference writer on the same character."""
    ink = logits.float().sigmoid()
    prediction = soft_centerline(((ink-.35)*2+.5).clamp(0, 1), steps=3)
    def normalize_trace(lines):
        return lines/lines.sum((1, 2, 3), keepdim=True).clamp_min(1.)

    real = target_line.float()
    true_delta = _pair_difference(normalize_trace(real))
    real_support = _pair_difference(_line_support(real))
    pred_delta = _pair_difference(normalize_trace(prediction))
    pred_support = _pair_difference(_line_support(prediction))
    actual_separation = (true_delta*real_support).sum((1, 2, 3)).clamp_min(0.)
    assignment = .5*(pred_delta*real_support+true_delta*pred_support).sum((1, 2, 3))
    evidence = (actual_separation-.045).clamp(0., .65)
    deficit = (.58*actual_separation-assignment).relu()
    loss = (deficit*evidence).sum()/evidence.sum().clamp_min(1.)
    identifiable = evidence > 0
    correct = ((assignment.detach()>0.) & identifiable).sum()/identifiable.sum().clamp_min(1.)
    return loss, correct


def content_override_loss(logits: torch.Tensor, target: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    """Supervise actual deviations from the warped printed form around visible pen strokes."""
    ink = target.float()
    with torch.no_grad():
        local_ink = F.max_pool2d(ink,5,stride=1,padding=2)
        local_form = F.max_pool2d(prior.float(),5,stride=1,padding=2)
        omitted = prior.float()*(1-local_ink).square()
        added = ink*(1-local_form).square()
        common = ink*prior.float()
        certainty = (2.*(ink-.5).abs()).clamp(0.,1.)
        weight = (omitted+added+.18*common)*certainty
    error = F.binary_cross_entropy_with_logits(logits.float(),ink,reduction="none")
    return (error*weight).sum()/weight.sum().clamp_min(1.)


def reference_layout_loss(logits: torch.Tensor, swapped: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Distinguish two actual versions of the same glyph by their reference-only layout evidence."""
    actual = F.avg_pool2d(target.float(),3,stride=1,padding=1)
    difference = _pair_difference(actual).abs().repeat_interleave(2,dim=0)
    visible = (difference-.075).clamp_min(0.)
    own = F.binary_cross_entropy_with_logits(logits.float(),target.float(),reduction="none")
    other = F.binary_cross_entropy_with_logits(swapped.float(),target.float(),reduction="none")
    discrepancy = ((own-other)*visible).sum((1,2,3))/visible.sum((1,2,3)).clamp_min(1.)
    valid = visible.sum((1,2,3))>1.
    return ((discrepancy+.035).relu()*valid).sum()/valid.sum().clamp_min(1.)


def sdt_style_pair_loss(predicted: torch.Tensor, target: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Match changes between same-glyph writers in a frozen SDT feature space."""
    generated = _pair_difference(predicted.float())
    expected = _pair_difference(target.float())
    evidence = _pair_difference(reference.float())
    reliability = (expected.norm(dim=-1)/1.35).clamp(0.,1.)
    direction_loss = 1-F.cosine_similarity(generated,expected,dim=-1,eps=.04)
    across_characters = F.cosine_similarity(expected,evidence,dim=-1,eps=.04).clamp_min(0.)
    prediction_similarity = F.cosine_similarity(generated,evidence,dim=-1,eps=.04)
    reference_loss = (.72*across_characters-prediction_similarity).relu()*across_characters
    feature_loss = (generated-expected).square().mean()
    return ((.38*direction_loss+.24*reference_loss)*reliability).mean()+.85*feature_loss
