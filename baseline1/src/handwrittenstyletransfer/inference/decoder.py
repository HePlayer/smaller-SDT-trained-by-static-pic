"""Content-guided decoding of the existing SDT mixture-density head."""

import numpy as np
import torch
from scipy import ndimage

from ..models.sdt import CompactSDT, mixture_parameters
from ..geometry.skeleton import EncodingConfig, PointBudgetError, encode_image
from ..geometry.trajectory import toward_guide

REFERENCE_CANVAS_SIZE = 128


def _slopes(ink: np.ndarray) -> tuple[float, float]:
    """Estimate vertical and horizontal stroke tilt from local edge normals."""
    gy, gx = np.gradient(ndimage.gaussian_filter(ink, 0.9))

    def slope(normal, cross):
        keep = (np.abs(cross) < 0.60*np.abs(normal)) & (np.abs(normal) > 0.15*np.abs(normal).max())
        energy = np.square(normal[keep]).sum()
        return float(-np.sum(normal[keep]*cross[keep])/energy) if energy > 1e-8 else 0.

    return slope(gx, gy), slope(gy, gx)


def encode_guide_geometry(content: np.ndarray, reference_side: int, budget: int,
                          preserve_bends: bool = False, *, allocate_by_shape: bool = False,
                          snap_junctions: bool = False) -> dict:
    """Extract source-frame paths in the order used by the guided decoder."""
    side = content.shape[-1]
    # Slight smoothing suppresses isolated serif tips before thinning printed glyphs.
    resolution_scale = side/reference_side
    gray = np.uint8(255*(1-np.clip(ndimage.gaussian_filter(content, .6*resolution_scale), 0, 1)))
    if not np.ptp(gray):
        return {}
    cfg = EncodingConfig(canvas_size=side, spacing=2*side/REFERENCE_CANVAS_SIZE,
                         padding=0, min_component_area=max(1,round(resolution_scale**2)),
                         max_points=budget, max_seq_len=budget+1, overflow_policy="simplify")
    try:
        return encode_image(gray,cfg,preserve_bends=preserve_bends,allocate_by_shape=allocate_by_shape,
                            snap_junctions=snap_junctions)
    except PointBudgetError:
        return {}


def _plan(content: np.ndarray, ref: np.ndarray, greedy: np.ndarray, budget: int,
          reference_form: np.ndarray | None = None, preserve_bends: bool = False, *,
          reference_layout_weight: float = 1., snap_junctions: bool = False) -> np.ndarray | None:
    """Express the standard character's paths in the reference writer's coordinate frame."""
    side = content.shape[-1]
    reference_pixels = np.argwhere(ref > max(0.04, 0.25*ref.max()))
    if budget < 2 or side < 8 or not len(reference_pixels) or not np.any(content):
        return None
    geometry = encode_guide_geometry(content,ref.shape[-1],budget,preserve_bends,snap_junctions=snap_junctions)
    if not geometry:
        return None
    seq = geometry["sequence"].copy()
    points = np.cumsum(seq[:-1, :2], axis=0)
    lo, hi = points.min(0), points.max(0)
    mid = (lo+hi)/2
    points -= mid
    ref_xy = reference_pixels[:, ::-1] * (2/(ref.shape[-1]-1)) - 1
    ref_span = np.ptp(ref_xy, axis=0)
    # The greedy rollout carries character-specific proportions. Bound its influence
    # when a truncated or malformed rollout occupies only a corner of the canvas.
    active = greedy[:np.flatnonzero(greedy[:, 4])[0]] if greedy[:, 4].any() else greedy
    if len(active):
        generated = np.cumsum(active[:, :2], axis=0)
        model_span = np.quantile(generated, .98, axis=0)-np.quantile(generated, .02, axis=0)
    else:
        model_span = hi-lo
    scale_reference = 1.18
    position_reference = (ref_xy.min(0)+ref_xy.max(0))/2
    vertical, horizontal = _slopes(ref)
    if reference_form is not None:
        standard = np.argwhere(reference_form > max(.04,.25*reference_form.max()))
        if len(standard):
            standard = standard[:, ::-1]*(2/(reference_form.shape[-1]-1))-1
            scale_reference = np.maximum(np.ptp(standard,axis=0),.20)
            position_reference -= (standard.min(0)+standard.max(0))/2
            sv, sh = _slopes(reference_form)
            vertical, horizontal = vertical-sv, horizontal-sh
    base_scale = np.clip(ref_span/scale_reference, .58, 1.16)
    model_scale = np.clip(model_span/np.maximum(hi-lo, .12), .5, 1.2)
    if reference_layout_weight != 1.:
        base_scale = 1.+reference_layout_weight*(base_scale-1.)
        vertical *= reference_layout_weight
        horizontal *= reference_layout_weight
        position_reference *= reference_layout_weight
    points *= .60*base_scale + .40*model_scale
    points = points @ np.array([[1, horizontal], [vertical, 1]], dtype=np.float32)
    points += .30*position_reference + .30*mid
    # Retain the whole layout of a large/sheared glyph, with room for the pen.
    extent = np.abs(points).max()
    if extent > .94:
        points *= .94/extent
    seq[:-1, :2] = points
    return seq  # absolute anchors; states identify the ends of template paths


def _guided_displacement(raw: torch.Tensor, goal: torch.Tensor, mixtures: int,
                         tolerance: torch.Tensor, observation: torch.Tensor | None = None) -> torch.Tensor:
    """Condition each predicted Gaussian displacement on a noisy spatial anchor."""
    logits, mx, my, lx, ly, rho, _ = mixture_parameters(raw, mixtures)
    vx, vy = (2*lx).exp(), (2*ly).exp()
    cov = rho*(lx+ly).exp()
    noise = tolerance[:, None].square()
    if observation is None:
        xx, yy, xy = noise, noise, torch.zeros_like(noise)
    else:
        xx, yy, xy = (value[:, None] for value in observation.unbind(1))
    a, b = vx+xx, vy+yy
    cross = cov+xy
    det = (a*b-cross.square()).clamp_min(1e-12)
    dx, dy = goal[:, :1]-mx, goal[:, 1:]-my
    ux, uy = (b*dx-cross*dy)/det, (a*dy-cross*dx)/det
    log_p = logits - .5*(det.log()+dx*ux+dy*uy)
    # Select the conditional mean of the most likely component.
    means = torch.stack((goal[:, :1]-xx*ux-xy*uy, goal[:, 1:]-xy*ux-yy*uy), dim=-1)
    result = means[torch.arange(len(raw), device=raw.device), log_p.argmax(-1)]
    # Respect narrow gaps even when the network predicts an overconfident outlier.
    error = result-goal
    if observation is not None:
        ex, ey = error.unbind(1)
        xx, yy, xy = observation.unbind(1)
        distance = (yy*ex.square()+xx*ey.square()-2*xy*ex*ey)/(xx*yy-xy.square()).clamp_min(1.e-12)
        return goal+error*(1.5/distance.clamp_min(1.e-8).sqrt()).clamp(max=1)[:, None]
    radius = 1.5*tolerance[:, None]
    return goal + error*(radius/error.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1)


def _anchor_covariance(plan: np.ndarray, guidance_px: float, perpendicular_scale: float) -> np.ndarray:
    """Keep small forward steps ordered and leave normal room away from other strokes."""
    points = plan[:-1, :2].astype(float)*((REFERENCE_CANVAS_SIZE-1)/2.)
    stroke = np.r_[0, np.cumsum(plan[:-2,3].astype(int))]
    segments = np.diff(points,axis=0)
    lengths = np.linalg.norm(segments,axis=1)
    drawn = (plan[:-2,2] > 0) & (lengths > 1.e-6)
    unit = segments/lengths[:,None].clip(1.e-6)
    options = np.tile([guidance_px**2,guidance_px**2,0.],(len(plan),1))
    for i, point in enumerate(points):
        incoming = i>0 and drawn[i-1]
        outgoing = i<len(drawn) and drawn[i]
        if not (incoming or outgoing):
            continue
        if incoming and outgoing and unit[i-1] @ unit[i] < .55:
            continue
        tangent = (unit[i-1] if incoming else 0.)+(unit[i] if outgoing else 0.)
        tangent /= np.linalg.norm(tangent)
        spacing = min(lengths[i-1] if incoming else np.inf,lengths[i] if outgoing else np.inf)
        forward = min(.83*guidance_px,max(.5,.45*spacing))
        nonlocal_path = (stroke[:-1] != stroke[i]) | (np.abs(np.arange(len(drawn))-i) > 3)
        eligible = drawn & nonlocal_path & (np.abs(unit@tangent) > .80)
        clearance = np.inf
        if eligible.any():
            start = points[:-1][eligible]
            step = segments[eligible]
            phase = ((point-start)*step).sum(1)/np.square(step).sum(1)
            projection = start+phase.clip(0,1)[:,None]*step
            clearance = float(np.linalg.norm(projection-point,axis=1).min())
        lateral = np.clip(.38*clearance,.50*guidance_px,perpendicular_scale*guidance_px)
        dx,dy = tangent
        options[i] = (forward**2*dx**2+lateral**2*dy**2, forward**2*dy**2+lateral**2*dx**2,
                      (forward**2-lateral**2)*dx*dy)
    return options.astype(np.float32)*(2/(REFERENCE_CANVAS_SIZE-1))**2


def _forward_progress(delta: torch.Tensor, segment: torch.Tensor, continuing: torch.Tensor) -> torch.Tensor:
    """Prevent a guided step from running backward along its current template segment."""
    length = segment.norm(dim=-1, keepdim=True)
    direction = segment/length.clamp_min(1.e-8)
    forward = (delta*direction).sum(-1, keepdim=True)
    shortage = (.18*length-forward).clamp_min(0.)
    return delta+continuing[:, None]*shortage*direction


def _connect_nearby(anchors: torch.Tensor, index: int, raw: torch.Tensor, mixtures: int,
                    strength: torch.Tensor) -> torch.Tensor:
    """Identify short path breaks supported by both pen-state and reference ink evidence."""
    previous, here, following, after = anchors[:, index-1:index+3].unbind(1)
    gap = following[:, :2]-here[:, :2]
    length = gap.norm(dim=-1)
    direction = torch.nn.functional.normalize(gap,dim=-1)
    approach = torch.nn.functional.normalize(here[:, :2]-previous[:, :2],dim=-1)
    departure = torch.nn.functional.normalize(after[:, :2]-following[:, :2],dim=-1)
    confidence = mixture_parameters(raw,mixtures)[-1].softmax(-1)[:,0]
    threshold = 2/(REFERENCE_CANVAS_SIZE-1)
    return (here[:,3].bool() & previous[:,2].bool() & following[:,2].bool()
            & (length >= threshold) & (length <= 4.5*threshold)
            & ((direction*approach).sum(-1) >= .65) & ((direction*departure).sum(-1) >= .65)
            & (confidence >= .58) & (strength > .10))


def _join_shared_points(sequence: np.ndarray, plan: np.ndarray) -> np.ndarray:
    """Reuse one coordinate where multiple template vertices meet, including loop closure."""
    # The skeleton can revisit one point. Independent predictions there can break a
    # loop or leave a gap at a junction. Keep the mean SDT displacement at that point.
    _, labels, counts = np.unique(np.round(plan[:-1, :2], 5), axis=0,
                                  return_inverse=True, return_counts=True)
    points = np.cumsum(sequence[:-1, :2], axis=0, dtype=np.float64)
    for label in np.flatnonzero(counts > 1):
        replicas = labels == label
        points[replicas] = points[replicas].mean(0)
    sequence[:-1, :2] = np.diff(points, axis=0, prepend=np.zeros((1, 2)))
    return sequence


def _free_sequences(model, styles, contents, tokens, mode, max_steps, temperature, generator):
    sequences = list(tokens.cpu().numpy())
    if (model.max_points is None or tokens.shape[1]!=model.max_points
            or min(max_steps,model.max_seq_len)<=model.max_points):
        return sequences

    # Exhausting the geometric budget still leaves one slot for EOS. Query
    # that state without committing another displacement or inventing a stop.
    unfinished = torch.nonzero(~tokens[...,4].bool().any(1),as_tuple=True)[0]
    if not len(unfinished):
        return sequences
    writer,glyph,_ = model.encode_style(styles[unfinished])
    content = model.content_encoder(contents[unfinished])
    pen = model.decode(content,writer.flatten(1,2),glyph.flatten(1,2),tokens[unfinished])[:,-1,-3:].float()
    state = (pen.argmax(-1) if mode=="mean" else
             torch.multinomial((pen/temperature).softmax(-1),1,generator=generator).squeeze(-1))
    for index in unfinished[state==2].tolist():
        sequences[index] = np.concatenate((sequences[index],np.array([[0,0,0,0,1]],dtype=sequences[index].dtype)))
    return sequences


@torch.inference_mode()
def generate_trajectories(model: CompactSDT, styles: torch.Tensor, contents: torch.Tensor, *,
                          mode: str, max_steps: int, min_steps: int, temperature: float,
                          generator: torch.Generator, guidance_px: float = 3.,
                          protect_progress: bool = False,
                          reference_forms: torch.Tensor | None = None,
                          reference_layout_weights: float | np.ndarray = 1.,
                          connection_strength: torch.Tensor | None = None,
                          target_guides: torch.Tensor | None = None,
                          preserve_guide_layout: bool = False,
                          preserve_bends: bool = False,
                          snap_junctions: bool = False,
                          separate_overlaps: bool = False,
                          adaptive_tolerance: float | None = None,
                          return_plans: bool = False) -> list[np.ndarray] | tuple[list[np.ndarray], list[np.ndarray | None]]:
    """Decode grayscale ink tensors in [0, 1] into arrays of [dx, dy, down, up, EOS]."""
    options = dict(max_steps=max_steps, min_steps=min_steps, temperature=temperature,
                   generator=generator)
    if mode != "guided":
        tokens = model.generate(styles,contents,mode=mode,**options)
        sequences = _free_sequences(model,styles,contents,tokens,mode,max_steps,temperature,generator)
        return (sequences, [None]*len(sequences)) if return_plans else sequences
    if not np.isfinite(guidance_px) or guidance_px <= 0:
        raise ValueError("guidance_px must be finite and positive")
    if adaptive_tolerance is not None and not .5 <= adaptive_tolerance < np.inf:
        raise ValueError("The perpendicular tolerance scale must be finite and at least 0.5")
    weights = np.asarray(reference_layout_weights,dtype=float)
    if (weights.ndim > 1 or weights.size not in (1,len(contents)) or
            not ((weights >= 0.) & (weights <= 1.)).all()):
        raise ValueError("Reference layout weights must be within [0, 1], with one value per batch or glyph")
    weights = np.broadcast_to(weights,(len(contents),))
    greedy = model.generate(styles, contents, mode="mean", **options).cpu().numpy()
    limit = min(max_steps, model.max_seq_len)
    budget = min(limit-1, model.max_points or limit-1)
    if reference_forms is not None and reference_forms.shape != contents.shape:
        raise ValueError("Standard reference forms must match the content batch shape")
    if target_guides is not None and (target_guides.ndim != 4 or target_guides.shape[:2] != contents.shape[:2]
                                     or target_guides.shape[-2] != target_guides.shape[-1]):
        raise ValueError("Target guides must have one square grayscale raster per content item")
    guide_images = contents if target_guides is None else target_guides
    templates = reference_forms[:, 0].cpu().numpy() if reference_forms is not None else [None]*len(greedy)
    if preserve_guide_layout:
        if target_guides is None:
            raise ValueError("Preserving layout requires a target guide")
        plans = []
        for image in guide_images[:, 0].cpu().numpy():
            geometry = encode_guide_geometry(image, contents.shape[-1], budget)
            plan = geometry["sequence"].copy() if geometry else None
            if plan is not None:
                plan[:, :2] = plan[:, :2].cumsum(0)
            plans.append(plan)
    else:
        plans = [_plan(im,ref,seq,budget,reference_form,preserve_bends,reference_layout_weight=weight,
                       snap_junctions=snap_junctions)
                 for im,ref,seq,reference_form,weight in
                 zip(guide_images[:, 0].cpu().numpy(),styles[:, 0, 0].cpu().numpy(),greedy,templates,weights)]
    if target_guides is not None and any(plan is None for plan in plans):
        originals = contents[:, 0].cpu().numpy()
        ref_images = styles[:, 0, 0].cpu().numpy()
        for i, plan in enumerate(plans):
            if plan is None:
                plans[i] = _plan(originals[i],ref_images[i],greedy[i],budget,templates[i],
                                 reference_layout_weight=weights[i],snap_junctions=snap_junctions)
    indices = [i for i, plan in enumerate(plans) if plan is not None]
    results = list(greedy)
    if not indices:
        return (results, plans) if return_plans else results
    lengths = [len(plans[i]) for i in indices]
    device = styles.device
    anchors = torch.zeros((len(indices), max(lengths), 5), device=device)
    anchors[..., 4] = 1
    covariance = torch.zeros((*anchors.shape[:2],3),device=device) if adaptive_tolerance is not None else None
    for j, i in enumerate(indices):
        anchors[j, :lengths[j]] = torch.from_numpy(plans[i]).to(device)
        if covariance is not None:
            values = _anchor_covariance(plans[i],guidance_px,adaptive_tolerance)
            covariance[j, :lengths[j]] = torch.from_numpy(values).to(device)
    writer, glyph, _ = model.encode_style(styles[indices])
    writer, glyph = writer.flatten(1, 2), glyph.flatten(1, 2)
    content = model.content_encoder(contents[indices])
    history = torch.zeros_like(anchors)
    position = torch.zeros_like(anchors[:, 0, :2])
    joining = connection_strength[indices].to(device) if connection_strength is not None else None
    for t in range(max(lengths)-1):
        raw = model.decode(content, writer, glyph, history[:, :t])[:, -1]
        at_start = history[:, t-1, 3] if t else torch.ones_like(position[:, 0])
        scale = 1-.30*at_start
        tolerance = (2*guidance_px/(REFERENCE_CANVAS_SIZE-1))*scale
        observation = covariance[:,t]*scale[:,None].square() if covariance is not None else None
        delta = _guided_displacement(raw, anchors[:, t, :2]-position, model.config["num_mixtures"], tolerance, observation)
        if protect_progress and t:
            segment = anchors[:, t, :2]-anchors[:, t-1, :2]
            continuing = anchors[:, t-1, 2].bool() & ~anchors[:, t, 4].bool()
            delta = _forward_progress(delta, segment, continuing)
        delta = (position+delta).clamp(-.98, .98)-position
        delta = torch.where(anchors[:, t, 4:5].bool(), 0., delta)
        history[:, t, :2] = delta
        history[:, t, 2:] = anchors[:, t, 2:]
        if joining is not None and 1 <= t < max(lengths)-2:
            connect = _connect_nearby(anchors,t,raw,model.config["num_mixtures"],joining)
            history[connect,t,2] = 1.
            history[connect,t,3] = 0.
        position += delta
    history[:, -1, 4] = 1
    for j, i in enumerate(indices):
        sequence = _join_shared_points(history[j, :lengths[j]].cpu().numpy(), plans[i])
        results[i] = toward_guide(sequence, plans[i], .65) if separate_overlaps else sequence
    return (results, plans) if return_plans else results
