"""Fit the bounded ink displacement field and the raster variant selector."""

from functools import lru_cache
import hashlib
from pathlib import Path
import random

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch.nn import functional as F

from ..geometry.ink_shape import centerline_distance, describe_ink
from ..inference.flow import (
    INK_FLOW_VARIANTS, SIDE, PairedInkFlow, aligned_ink, ink_flow_variants, ink_quality_cues,
    ink_variant_measurements, prepare_ink_flow,
)
from .corpus import Panel, read_ink
from .sdt import load_checkpoint


def aligned(panel: Panel, paths: list[Path], device: torch.device) -> torch.Tensor:
    return torch.cat([aligned_ink(panel.batch(paths[i:i + 128], device)) for i in range(0, len(paths), 128)])


def signed_distance(ink: np.ndarray) -> np.ndarray:
    mask = ink >= .5
    distance = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    return np.clip(distance, -4, 4).astype(np.float32) / 4


def matching_cost(prediction: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    weight = (1.25 - truth.abs()).clamp_min(.25)
    return (F.smooth_l1_loss(prediction, truth, beta=.23, reduction="none") * weight).mean((1, 2, 3))


def fit_flow(panel: Panel, checkpoint: Path, device: torch.device, steps: int, seed: int) -> dict:
    paths = [panel.handwriting(w, code) for w in panel.writers for code in panel.codes]
    stack = aligned(panel, paths, device)
    distance = np.stack([signed_distance(img) for img in stack[:, 0].cpu().numpy()])
    n, c = len(panel.writers), len(panel.codes)
    ink = stack.reshape(n, c, 1, SIDE, SIDE)
    fields = torch.from_numpy(distance).to(device).reshape_as(ink)
    content = aligned(panel, [panel.printed(code) for code in panel.codes], device)
    model = PairedInkFlow().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.025)
    rng = random.Random(seed)
    axis = torch.linspace(-1, 1, SIDE, device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((x, y), dim=-1)[None]
    history = []
    for step in range(1, steps + 1):
        identities = [rng.sample(range(n), 3) for _ in range(20)]
        characters = [rng.sample(range(c), 2) for _ in range(20)]
        a, b, donor = torch.as_tensor(identities, device=device).T
        s, t = torch.as_tensor(characters, device=device).T
        source = torch.cat((a, b))
        d, r, g = (v.repeat(2) for v in (donor, s, t))
        flow = model(ink[d, g], content[g], ink[source, r], ink[d, r], content[r])
        at = grid + flow.permute(0, 2, 3, 1) * (2 / (SIDE - 1))
        prediction = F.grid_sample(fields[d, g], at, padding_mode="border", align_corners=True)
        direct = matching_cost(prediction, fields[source, g]).reshape(2, -1).mean(0)
        swapped = matching_cost(prediction, fields[torch.cat((b, a)), g]).reshape(2, -1).mean(0)
        smooth = sum(torch.diff(flow, dim=i).abs().mean() for i in (2, 3))
        loss = direct.mean() + .045 * F.softplus((direct - swapped) / .055).mean() + .025 * smooth + .012 * flow.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step % 150 == 0 or step == steps:
            history.append(dict(step=step, loss=float(loss.detach()), assignment_win=float((direct < swapped).float().mean())))
            print(f"Ink flow {step}/{steps} | loss {history[-1]['loss']:.4f}", flush=True)
    return dict(format_version=1, kind="sdt_paired_ink_flow", fit_authors=n, fit_codes=list(panel.codes),
                training_cells=n*c, steps=steps, history=history,
                weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
                sdt_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())


@torch.inference_mode()
def fit_quality(development: Panel, training: Panel, flow_path: Path, device: torch.device,
                count: int, seed: int) -> dict:
    """Fit gains over cubic rendering using genuine donors and held-out Train authors."""
    model = PairedInkFlow().to(device).eval()
    model.load_state_dict(load_checkpoint(flow_path)["weights"])
    rng = random.Random(seed)
    cues, gains = [], []
    @lru_cache(maxsize=128)
    def prepare(path):
        return aligned(development, [path], device)
    for i in range(count):
        writer = development.writers[i % len(development.writers)]
        donor = rng.choice(training.writers)
        reference, target = rng.sample(development.codes, 2)
        frame = Image.fromarray(255 - read_ink(training.handwriting(donor, target))).resize((128, 128), Image.Resampling.LANCZOS)
        pixels, box, low = prepare_ink_flow([frame], device)
        flow = model(low, prepare(development.printed(target)), prepare(development.handwriting(writer, reference)),
                     prepare(training.handwriting(donor, reference)), prepare(development.printed(reference)))
        variants = ink_flow_variants(frame, pixels, box, flow)
        penalty, measured = ink_variant_measurements(variants)
        truth = describe_ink(read_ink(development.handwriting(writer, target)).astype(np.float32) / 255)[1]
        costs = []
        for image, stats in zip(variants, measured, strict=True):
            axis = describe_ink(1 - np.asarray(image, dtype=np.float32) / 255)[1]
            costs.append(centerline_distance(axis, truth) - .18 * stats["edge_contrast"] + .06 * stats["width_px"])
        cues.extend(ink_quality_cues(penalty, measured)[1:])
        gains.extend(costs[0] - np.asarray(costs[1:]))
    x = np.asarray(cues)
    scale = np.sqrt(np.square(x).mean(0)).clip(.001)
    normalized = x / scale
    weights = np.linalg.solve(normalized.T @ normalized + .24 * len(x) * np.eye(x.shape[1]),
                              normalized.T @ np.asarray(gains))
    print(f"Ink quality | fitted on {count} donor/reference pairs", flush=True)
    return dict(format_version=1, flow_sha256=hashlib.sha256(flow_path.read_bytes()).hexdigest(),
                variants=list(INK_FLOW_VARIANTS), scale=scale.tolist(), weights=weights.tolist(), threshold=0.)
