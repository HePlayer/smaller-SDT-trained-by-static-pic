"""SDT pen movement/state losses plus WriterNCE and GlyphNCE."""

import math

import torch
from torch.nn import functional as F

from ..models.sdt import mixture_parameters
from ..geometry.soft_raster import ink_reconstruction, rollout_reconstruction, soft_ink


def contrastive_loss(views: torch.Tensor, labels: torch.Tensor | None = None,
                      temperature: float = 0.07) -> torch.Tensor:
    # .float() alone does not disable autocast for matrix multiplication.
    with torch.autocast(device_type=views.device.type, enabled=False):
        return _contrastive_loss_fp32(views, labels, temperature)


def _contrastive_loss_fp32(views: torch.Tensor, labels: torch.Tensor | None,
                          temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("Contrastive temperature must be positive")
    batch, count, _ = views.shape
    features = F.normalize(views.float(), dim=-1).reshape(batch * count, -1)
    labels = torch.arange(batch, device=views.device) if labels is None else labels
    labels = labels.repeat_interleave(count)
    diagonal = torch.eye(batch * count, dtype=torch.bool, device=views.device)
    positive = (labels[:, None] == labels[None, :]) & ~diagonal
    logits = features @ features.T / temperature
    logits = logits.masked_fill(diagonal, -torch.inf)
    log_probabilities = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    # Avoid 0 * -inf on the diagonal, including batch_size=1.
    selected = torch.where(positive, log_probabilities, 0)
    return -(selected.sum(1) / positive.sum(1).clamp_min(1)).mean()


def sdt_loss(outputs: dict, targets: torch.Tensor, valid: torch.Tensor,
             writer_ids: torch.Tensor, model_config: dict, loss_config: dict,
             state_valid: torch.Tensor | None = None, *, target_ink: torch.Tensor | None = None,
             clean_targets: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    with torch.autocast(device_type=outputs["predictions"].device.type, enabled=False):
        return _sdt_loss_fp32(outputs, targets, valid, writer_ids, model_config, loss_config,
                              state_valid, target_ink, clean_targets)


def _sdt_loss_fp32(outputs: dict, targets: torch.Tensor, valid: torch.Tensor,
                   writer_ids: torch.Tensor, model_config: dict,
                   loss_config: dict, state_valid: torch.Tensor | None,
                   target_ink: torch.Tensor | None, clean_targets: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
    raw = outputs["predictions"]
    logits, mx, my, lx, ly, rho, pen = mixture_parameters(raw, model_config["num_mixtures"])
    x, y = targets[..., 0:1].float(), targets[..., 1:2].float()
    normalized_x = (x-mx) / lx.exp()
    normalized_y = (y-my) / ly.exp()
    variance = (1-rho.square()).clamp_min(1e-5)
    quadratic = (normalized_x.square() + normalized_y.square()
                 - 2*rho*normalized_x*normalized_y) / variance
    log_density = -math.log(2*math.pi) - lx - ly - 0.5*variance.log() - 0.5*quadratic
    nll = -torch.logsumexp(F.log_softmax(logits, -1) + log_density, -1)
    movement_mask = valid & (targets[..., 4] < 0.5)
    movement = nll[movement_mask].mean() if movement_mask.any() else raw.sum() * 0
    state_targets = targets[..., 2:].argmax(-1)
    state_weights = loss_config.get("state_class_weights")
    weights = pen.new_tensor(state_weights) if state_weights is not None else None
    state_mask = valid if state_valid is None else valid & state_valid
    state = F.cross_entropy(pen[state_mask],state_targets[state_mask],weight=weights) if state_mask.any() else pen.sum()*0.
    writer = contrastive_loss(outputs["writer_views"], writer_ids, loss_config["temperature"])
    glyph = contrastive_loss(outputs["glyph_views"], temperature=loss_config["temperature"])
    loss = (movement + loss_config["pen_state_weight"] * state
            + loss_config["writer_nce_weight"] * writer
            + loss_config["glyph_nce_weight"] * glyph)
    endpoint_weight = loss_config.get("endpoint_weight", 0.)
    reconstruction_weight = loss_config.get("reconstruction_weight", 0.)
    repair_window = loss_config.get("reconstruction_mode", "whole") == "rollout"
    if endpoint_weight or (reconstruction_weight and not repair_window):
        mean = (torch.stack((mx, my), dim=-1)*logits.softmax(-1)[..., None]).sum(-2)
    if endpoint_weight:
        at_start = torch.ones_like(valid)
        at_start[:, 1:] = state_targets[:, :-1] == 1
        offset_error = F.smooth_l1_loss(mean, targets[..., :2], reduction="none", beta=.05).sum(-1)
        jump = at_start & movement_mask
        local = movement_mask & ~at_start
        distance = ((offset_error*jump).sum()/jump.sum().clamp_min(1)
                    + .5*(offset_error*local).sum()/local.sum().clamp_min(1))
        loss = loss + endpoint_weight*distance
    metrics = {"loss": float(loss.detach()), "movement_nll": float(movement.detach()),
               "state_ce": float(state.detach()), "writer_nce": float(writer.detach()),
               "glyph_nce": float(glyph.detach()),
               "state_accuracy": float((pen.argmax(-1)==state_targets)[state_mask].float().mean()) if state_mask.any() else 0.,
               "state_supervised_fraction": float(state_mask.sum()/valid.sum().clamp_min(1))}
    if reconstruction_weight:
        if target_ink is None or clean_targets is None:
            raise ValueError("Ink reconstruction requires the source ink mask and clean trajectory")
        size, radius = loss_config["reconstruction_size"], loss_config["reconstruction_radius"]
        if repair_window:
            window = outputs.get("rollout_window")
            reconstruction = raw.new_zeros(()) if window is None else rollout_reconstruction(
                window, logits, mx, my, pen, clean_targets, movement_mask, target_ink, size, radius)
            metrics["reconstruction_window_used"] = float(window is not None)
        else:
            # Displacements are relative to the actual decoder prefix.
            origin = clean_targets[..., :2].float().cumsum(1) - targets[..., :2]
            ink = soft_ink(origin + mean, pen.softmax(-1)[..., 0], movement_mask, size, radius)
            reconstruction = ink_reconstruction(ink, target_ink)
        loss = loss + reconstruction_weight * reconstruction
        metrics.update(trajectory_objective=metrics["loss"], reconstruction_loss=float(reconstruction.detach()),
                       loss=float(loss.detach()))
    # A majority-down classifier can exceed 90% while never lifting or ending.
    decisions = pen.argmax(-1)
    recalls = []
    for index, name in enumerate(("down", "up", "end")):
        selected = state_mask & (state_targets == index)
        support = int(selected.sum())
        recall = float((decisions[selected] == index).float().mean()) if support else 0.0
        metrics[f"state_{name}_recall"] = recall
        metrics[f"state_{name}_fraction"] = support / max(1,int(state_mask.sum()))
        if support:
            recalls.append(recall)
    metrics["state_balanced_accuracy"] = sum(recalls)/max(1,len(recalls))
    metrics["state_always_down_accuracy"] = metrics["state_down_fraction"]
    boundary = torch.ones_like(valid)
    boundary[:, 1:] = state_targets[:, :-1] == 1
    for name, selected in (("within_path", movement_mask & ~boundary),
                           ("path_start", movement_mask & boundary)):
        metrics[f"movement_{name}_nll"] = float(nll[selected].detach().mean()) if selected.any() else 0.0
    return loss, metrics
