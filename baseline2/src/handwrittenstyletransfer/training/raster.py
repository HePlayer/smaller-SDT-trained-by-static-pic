"""Balanced same-character, different-writer episodes for raster training."""

from __future__ import annotations

import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from ..models.author import AuthorMetric, reference_preference
from ..common.config import fingerprint
from ..data.dataset import character_code, load_manifest
from ..models.diffusion import InkDiffusion, noise_weights
from ..data.episodes import quantile_writers, select_trait_pairs, writer_trait_bank
from .shape_pairs import glyph_writer_profiles, rare_target_weights, shape_matched_writers
from .forms import FormBank, FormSelector, form_description, form_distances
from ..geometry.ink_shape import observed_centerlines, sharpen_geometry
from .topology import (
    content_override_loss, reference_layout_loss, reference_response_loss, sdt_style_pair_loss, trace_pair_loss,
    writer_topology_loss,
)
from ..models.frozen_style import FrozenSDTStyle
from ..models.recognizer import GlyphEncoder
from ..models.raster import InkTransfer, StyleBlock, ink_box, junction_loss, load_ink, normalize_ink, raster_loss, remap_box
from .sdt import atomic_checkpoint, load_checkpoint


class InkDiscriminator(torch.nn.Module):
    """Judge local ink sharpness while observing the target character."""

    def __init__(self):
        super().__init__()
        from torch import nn
        self.layers = nn.ModuleList([
            nn.Conv2d(2, 32, 4, 2, 1),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.Conv2d(64, 96, 4, 2, 1),
        ])
        self.final = nn.Conv2d(96, 1, 3, padding=1)

    def forward(self, content: torch.Tensor, handwriting: torch.Tensor) -> list[torch.Tensor]:
        x = torch.cat((content, handwriting), dim=1)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), .2)
            features.append(x)
        return [*features, self.final(x)]


def build_bank(config: dict) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Cache antialiased uint8 glyphs using one common character vocabulary."""
    if float(config["data"].get("minimum_writer_coverage", 1.)) < 1:
        raise ValueError("Missing writer glyphs are supported by diffusion training")
    glyphs, canonical, writers, codes, _ = build_diffusion_bank(config)
    return glyphs, canonical, writers, codes


def build_diffusion_bank(config: dict) -> tuple[np.ndarray, np.ndarray, list[str], list[str], np.ndarray | None]:
    """Cache raster glyphs and record which writer/character entries actually exist."""
    data = config["data"]
    manifest = load_manifest(config)
    requested = data.get("writer_ids")
    if requested is None:
        writers = sorted(manifest["train"])[:data["train_writers"]]
    else:
        writers = list(requested)
        if len(set(writers)) != len(writers) or set(writers)-manifest["train"].keys():
            raise ValueError("writer_ids must contain unique writers from the Train partition")
    validation = data["validation_writers"]
    if validation < 2 or len(writers)-validation < 2:
        raise ValueError("Raster training needs at least two training and two validation writers")
    writer_codes = [set(manifest["train"][w]) for w in writers]
    shared = sorted(set.intersection(*writer_codes))
    limit = data["characters"]
    if limit < 2:
        raise ValueError("At least two raster characters are required")
    rng = random.Random(config["seed"])
    dense_order = rng.sample(shared, min(len(shared), limit))
    codes = sorted(dense_order)
    dense_codes = codes.copy()
    coverage = float(data.get("minimum_writer_coverage", 1.))
    sparse_fraction = float(data.get("incomplete_character_fraction", 1. if coverage < 1 else 0.))
    required = {character_code(code) for code in data.get("required_characters", [])}
    if not 0 < coverage <= 1 or not 0 <= sparse_fraction <= 1 or len(required) > limit:
        raise ValueError("Invalid raster character coverage, incomplete fraction or required character count")
    if coverage < 1 or required:
        counts = Counter(code for owned in writer_codes for code in owned)
        eligible = {code for code, count in counts.items() if count >= coverage*len(writers)}
        if required - eligible:
            raise ValueError(f"Required characters below writer coverage: {sorted(required-eligible)}")
        limit = min(limit, len(eligible))
        sparse = eligible - set(shared)
        candidates = sorted(sparse - required)
        requested_sparse = max(round(limit*sparse_fraction), limit-len(shared))
        incomplete = min(len(candidates), limit-len(required), max(0, requested_sparse-len(required & sparse)))
        selected = required | set(rng.sample(candidates, incomplete))
        dense = [code for code in dense_order if code not in selected]
        codes = sorted(selected | set(dense[:limit-len(selected)]))
    if len(codes) < 2:
        raise ValueError("At least two characters with sufficient writer coverage are required")

    availability = None
    if "minimum_writer_coverage" in data:
        availability = np.asarray([[code in owned for code in codes] for owned in writer_codes])
        split = len(writers)-validation
        for group in (availability[:split], availability[split:]):
            counts = np.sort(group.sum(1))
            if counts[0]+counts[1]-len(codes) < 2:
                present = group.astype(np.int32)
                if np.any(np.triu(present @ present.T < 2, k=1)):
                    raise ValueError("Each pair of authors within a split needs two shared raster characters")

    root = Path(manifest["root"])
    side = data["image_size"]
    keys = [1, manifest["root"], manifest["signature"], side, writers]
    cache_dir = Path(data["raster_cache"])
    cache = cache_dir / f"{fingerprint([*keys, codes])}.npz"
    if not cache.is_file():
        print(f"Building raster bank for {len(writers)} writers and {len(codes)} glyphs", flush=True)
        previous = cache_dir / f"{fingerprint([*keys, dense_codes])}.npz"
        reused = np.empty(0, dtype=int)
        if previous != cache and previous.is_file():
            dense_index = {code: i for i, code in enumerate(dense_codes)}
            reused = np.asarray([i for i, code in enumerate(codes) if code in dense_index], dtype=int)
            source = [dense_index[codes[i]] for i in reused]
            with np.load(previous, allow_pickle=False) as bank:
                previous_glyphs = bank["glyphs"]
            print(f"Reusing {len(reused)} characters from {previous.name}", flush=True)

        decode_indices = sorted(set(range(len(codes))) - set(reused))
        def read_writer(index: int) -> np.ndarray:
            directory = root / "StyleDataset" / "Train" / writers[index]
            raster = np.zeros((len(codes), side, side), dtype=np.uint8)
            if reused.size:
                raster[reused] = previous_glyphs[index, source]
            for position in decode_indices:
                if availability is None or availability[index, position]:
                    raster[position] = load_ink(directory / f"{codes[position]}.jpg", side)
            return raster

        glyphs = np.empty((len(writers), len(codes), side, side), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=data["decode_workers"]) as executor:
            for i, images in enumerate(executor.map(read_writer, range(len(writers)))):
                glyphs[i] = images
                if (i+1) % 10 == 0:
                    print(f"Decoded {i+1}/{len(writers)} writers", flush=True)
        canonical = np.stack([load_ink(root/"StructDataset"/f"char_{code}.jpg", side)
                              for code in codes])
        cache_dir.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as stream:
                temp = Path(stream.name)
                np.savez(stream, glyphs=glyphs, canonical=canonical)
            temp.replace(cache)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return glyphs, canonical, writers, codes, availability
    print(f"Loading raster bank {cache}", flush=True)
    with np.load(cache, allow_pickle=False) as bank:
        return bank["glyphs"], bank["canonical"], writers, codes, availability


def sample_batch(bank: torch.Tensor, canonical: torch.Tensor, batch: int,
                 generator: torch.Generator, return_labels: bool = False,
                 reference_forms: bool = False, reference_labels: bool = False, *,
                 availability: torch.Tensor | None = None,
                 target_weights: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
    """Adjacent examples share target identity and have distinct writers."""
    if batch < 2 or batch % 2:
        raise ValueError("Raster batch size must be a positive multiple of two")
    device = bank.device
    writers, alphabet = bank.shape[:2]
    a = torch.randint(writers, (batch//2,), device=device, generator=generator)
    b = (a+torch.randint(1, writers, a.shape, device=device, generator=generator)) % writers
    writer_ids = torch.stack((a, b), dim=1).flatten()
    if availability is None and target_weights is None:
        target_ids = torch.randint(alphabet, a.shape, device=device, generator=generator)
        reference_ids = (target_ids+torch.randint(1, alphabet, a.shape, device=device, generator=generator)) % alphabet
    else:
        shared = ((availability[a] & availability[b]).float() if availability is not None
                  else torch.ones((len(a), alphabet), device=device))
        if target_weights is None:
            target_ids, reference_ids = torch.multinomial(shared, 2, generator=generator).unbind(1)
        else:
            probabilities = shared*torch.maximum(target_weights[a], target_weights[b])
            targets = torch.multinomial(probabilities, 1, generator=generator)
            shared.scatter_(1, targets, 0.)
            target_ids = targets.squeeze(1)
            reference_ids = torch.multinomial(shared, 1, generator=generator).squeeze(1)
    target_ids = target_ids.repeat_interleave(2)
    reference_ids = reference_ids.repeat_interleave(2)
    content = canonical[target_ids, None].float()/255
    reference = bank[writer_ids, reference_ids, None].float()/255
    target = normalize_ink(bank[writer_ids, target_ids, None].float()/255)
    episode = content, reference, target, writer_ids
    if return_labels:
        episode = (*episode, target_ids)
    if reference_forms:
        episode = (*episode, canonical[reference_ids, None].float()/255)
    return (*episode, reference_ids) if reference_labels else episode


def augment_reference_geometry(reference: torch.Tensor, target: torch.Tensor,
                               rng: torch.Generator, probability: float
                               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Teach one-shot compensation for writing traits across two different glyphs."""
    batch, _, height, width = reference.shape
    device = reference.device
    apply = (torch.rand((batch, 1, 1), device=device, generator=rng) < probability).float()
    draw = 2*torch.rand((batch, 6, 1, 1), device=device, generator=rng)-1
    shear, slope, narrow, tall, bend, shift = draw.unbind(1)
    y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=device),
                          torch.linspace(-1, 1, width, device=device), indexing="ij")
    new_x = x + apply*(.22*shear*y+.14*narrow*x+.10*bend*(y.square()-.2))
    new_y = y + apply*(.16*slope*x+.11*tall*y+.08*shift)
    grid = torch.stack((new_x, new_y), dim=-1)
    # Ink contrast is a scanning variation. Only the geometry is shared.
    altered_reference = F.grid_sample(reference, grid, align_corners=True)
    altered_target = F.grid_sample(target, grid, align_corners=True)
    return altered_reference, altered_target


def augment_reference_scan(reference: torch.Tensor, rng: torch.Generator, fraction: float) -> torch.Tensor:
    """Vary scanner contrast and stroke fringe while preserving the observed glyph."""
    shape = (len(reference),1,1,1)
    device = reference.device
    use = torch.rand(shape,device=device,generator=rng) < fraction
    width = .31*(2*torch.rand(shape,device=device,generator=rng)-1)
    exposure = .68+.32*torch.rand(shape,device=device,generator=rng)
    gamma = .82+.53*torch.rand(shape,device=device,generator=rng)
    broad = F.max_pool2d(reference,3,stride=1,padding=1)
    narrow = -F.max_pool2d(F.pad(-reference,(1,1,1,1)),3,stride=1)
    fringe = torch.where(width>=0,broad,narrow)
    altered = torch.lerp(reference,fringe,width.abs()).clamp(0.,1.).pow(gamma)*exposure
    return torch.where(use,altered,reference)


def train_raster(config: dict, device: torch.device) -> Path:
    """Train with author-disjoint validation and save resumeless inference checkpoints."""
    from ..common.config import seed_everything
    seed_everything(config["seed"])
    train = config["training"]
    directory = Path(config["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    glyphs, canonical, writers, codes = build_bank(config)
    bank = torch.from_numpy(glyphs).to(device)
    forms = torch.from_numpy(canonical).to(device)
    split = len(writers)-config["data"]["validation_writers"]
    trait_fraction = train.get("trait_pair_fraction", 0.)
    quantile_fraction = train.get("quantile_pair_fraction", 0.)
    shape_fraction = train.get("shape_pair_fraction", 0.)
    if not 0. <= trait_fraction <= 1.:
        raise ValueError("trait_pair_fraction must be in [0, 1]")
    if not 0. <= quantile_fraction <= 1.:
        raise ValueError("quantile_pair_fraction must be in [0, 1]")
    if not 0. <= shape_fraction <= 1. or quantile_fraction+shape_fraction>1.:
        raise ValueError("Shape and quantile fractions must fit in one batch")
    trait_profile = order = None
    if trait_fraction or quantile_fraction:
        source = load_manifest(config)["signature"]
        profile = writer_trait_bank(glyphs, writers, codes, split,
                                    Path(config["data"]["raster_cache"]), device, source)
        if trait_fraction:
            trait_profile = profile
        if quantile_fraction:
            order = profile[:split].argsort(dim=0)
    shape_profile = (glyph_writer_profiles(glyphs,writers,codes,split,Path(config["data"]["raster_cache"]),device,
                                          load_manifest(config)["signature"])[:split] if shape_fraction else None)
    content_fonts = train.get("content_fonts")
    alternates = FormBank.build(canonical, codes, content_fonts, device) if content_fonts else None
    selector = FormSelector(len(alternates.names)).to(device) if alternates is not None else None
    if alternates is not None:
        coverage = dict(zip(alternates.names, alternates.available.sum(0).tolist()))
        print(f"Content form coverage: {coverage}", flush=True)
    model = InkTransfer(**config.get("model", {}))
    model = model.to(device=device, memory_format=torch.channels_last)
    topology_pair_weight = train.get("topology_pair_weight", 0.)
    trace_pair_weight = train.get("trace_pair_weight", 0.)
    override_weight = train.get("content_override_weight", 0.)
    layout_weight = train.get("reference_layout_weight", 0.)
    if topology_pair_weight < 0 or (topology_pair_weight and model.centerline_head is None):
        raise ValueError("Writer topology loss requires a nonnegative weight and a centerline head")
    if trace_pair_weight < 0 or (trace_pair_weight and model.centerline_head is None):
        raise ValueError("Writer trace loss requires a nonnegative weight and a centerline head")
    if override_weight < 0 or (override_weight and not model.use_flow):
        raise ValueError("Content override supervision requires a nonnegative weight and flow")
    if layout_weight < 0 or (layout_weight and model.reference_keys is None):
        raise ValueError("Layout supervision requires a nonnegative weight and reference layout")
    style_checkpoint = train.get("sdt_style_checkpoint")
    sdt_style = FrozenSDTStyle(style_checkpoint, device) if style_checkpoint else None
    if bool(sdt_style) != (model.sdt_style_adapter is not None):
        raise ValueError("Raster model sdt_style_dim and sdt_style_checkpoint must be given together")
    if sdt_style is not None and sdt_style.dimension != config["model"]["sdt_style_dim"]:
        raise ValueError("SDT reference feature size does not match raster adapter")
    supervision_weight = train.get("sdt_style_supervision_weight",0.)
    if supervision_weight < 0 or (supervision_weight and not train.get("sdt_style_supervision_checkpoint")):
        raise ValueError("SDT style supervision requires a checkpoint and nonnegative weight")
    style_supervisor = FrozenSDTStyle(train["sdt_style_supervision_checkpoint"],device) if supervision_weight else None
    warm_start = train.get("warm_start")
    if warm_start:
        initial = load_checkpoint(warm_start)
        if initial["kind"] != "ink_transfer":
            raise ValueError("Raster fine tuning needs an InkTransfer checkpoint")
        if (model.centerline_head is None and model.relative_encoder is None and model.sdt_style_adapter is None
                and model.content_gate is None):
            model.load_state_dict(initial["model"])
        else:
            incompatible = model.load_state_dict(initial["model"], strict=False)
            if (any(not name.startswith(("centerline_head.", "relative_encoder.", "relative_project.",
                                         "sdt_style_adapter.", "content_gate.", "reference_keys.",
                                         "reference_values.", "reference_blend.", "reference_correction."))
                    for name in incompatible.missing_keys)
                    or incompatible.unexpected_keys):
                raise ValueError(f"Incompatible raster warm start: {incompatible}")
    classifier_snapshot = train.get("content_scorer")
    scorer = None
    if classifier_snapshot:
        snapshot = load_checkpoint(classifier_snapshot)
        if snapshot["kind"] != "ink_recognition":
            raise ValueError("Expected a glyph identity scorer checkpoint")
        vocabulary = {code: index for index, code in enumerate(snapshot["codes"])}
        target_classes = torch.tensor([vocabulary.get(code, -1) for code in codes], device=device)
        if not bool((target_classes >= 0).any()):
            raise ValueError("The content scorer knows none of the training characters")
        scorer = GlyphEncoder().to(device=device, memory_format=torch.channels_last).eval()
        scorer.load_state_dict(snapshot["model"])
        scorer.requires_grad_(False)
        class_weights = F.normalize(snapshot["head"]["weight"].to(device), dim=1)
    classification = torch.nn.Linear(96, split).to(device)
    if train.get("freeze_shape_decoder", False):
        # Update only reference features and channel modulation. Keep the
        # learned spatial filters, flow, placement, and two ink heads fixed.
        if model.sdt_style_adapter is None:
            raise ValueError("freeze_shape_decoder requires an SDT style adapter")
        model.requires_grad_(False)
        model.sdt_style_adapter.requires_grad_(True)
        if train.get("tune_modulation", True):
            for module in model.modules():
                if isinstance(module, StyleBlock):
                    module.affine.requires_grad_(True)
    if train.get("reference_layout_only",False):
        if model.reference_keys is None:
            raise ValueError("Reference layout training requires layout modules")
        model.requires_grad_(False)
        for module in (model.reference_keys,model.reference_values,model.reference_blend,model.reference_correction):
            module.requires_grad_(True)
    projection_anchor_weight = float(train.get("reference_projection_anchor", 0.))
    projection_anchor = None
    if train.get("reference_projection_only", False):
        model.requires_grad_(False)
        projection = model.style_projection[-1].requires_grad_(True)
        projection_anchor = [(p, p.detach().clone()) for p in projection.parameters()]
    if not 0 <= projection_anchor_weight < np.inf or (projection_anchor_weight and projection_anchor is None):
        raise ValueError("A reference projection anchor requires projection-only adaptation")
    author_weight = train.get("author_metric_weight", 0.)
    author = None
    if author_weight:
        snapshot = load_checkpoint(train["author_metric"])
        if snapshot.get("kind") != "author_metric":
            raise ValueError("Expected a reference-conditioned author metric checkpoint")
        author = AuthorMetric().to(device=device, memory_format=torch.channels_last).eval()
        author.load_state_dict(snapshot["model"])
        author.requires_grad_(False)
    teacher_weight = train.get("ink_teacher_weight", 0.)
    response_weight = float(train.get("reference_teacher_weight", 0.))
    response_gain = float(train.get("reference_teacher_gain", 1.))
    teacher_checkpoint = train.get("ink_teacher_checkpoint", warm_start)
    if response_weight < 0 or not np.isfinite(response_weight) or not 0 < response_gain < np.inf:
        raise ValueError("Invalid reference teacher weight or gain")
    teacher = None
    if teacher_weight or response_weight:
        if not teacher_checkpoint:
            raise ValueError("Raster teacher supervision requires an ink teacher checkpoint")
        teacher_state = load_checkpoint(teacher_checkpoint)
        if teacher_state.get("kind") != "ink_transfer":
            raise ValueError("Raster teacher supervision requires an InkTransfer checkpoint")
        teacher = InkTransfer(**teacher_state["config"]["model"]).to(device).eval()
        if response_weight and (teacher.align_boxes != model.align_boxes or teacher.sdt_style_adapter is not None):
            raise ValueError("Reference teacher supervision requires matching ink frames and a self-contained teacher")
        teacher.load_state_dict(teacher_state["model"])
        teacher.requires_grad_(False)
    groups = [{"params": [*model.parameters(), *classification.parameters()]}]
    if selector is not None:
        groups.append({"params": selector.parameters(), "lr": train.get("form_selector_lr", .00065)})
    opt = torch.optim.AdamW(groups, lr=train["lr"])
    adversarial_weight = train.get("adversarial_weight", 0.)
    critic = InkDiscriminator().to(device=device, memory_format=torch.channels_last)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=.0002, betas=(.5, .99))
    random_train = torch.Generator(device=device).manual_seed(config["seed"])
    scan_augmentation = train.get("reference_scan_augmentation", 0.)
    scan_weight = train.get("reference_scan_invariance_weight", .045)
    if not 0. <= scan_augmentation <= 1. or scan_weight < 0.:
        raise ValueError("Reference scan augmentation requires a fraction in [0, 1] and nonnegative weight")
    random_scan = torch.Generator(device=device).manual_seed(config["seed"]+477)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    relative = model.uses_reference_form
    use_reference_forms = relative or author is not None
    best = float("inf")
    trait_proportion = []
    for step in range(1, train["steps"]+1):
        model.train()
        batch_size = train["batch_size"]
        episode = sample_batch(
            bank[:split], forms, batch_size*3 if trait_profile is not None else batch_size,
            random_train, return_labels=True, reference_forms=use_reference_forms,
            reference_labels=(alternates is not None or trait_profile is not None or order is not None
                              or shape_profile is not None),
        )
        if trait_profile is not None:
            selected, consistency = select_trait_pairs(episode[3], episode[4], episode[-1], trait_profile,
                                                       batch_size//2, trait_fraction)
            episode = tuple(block[selected] for block in episode)
            trait_proportion.append(consistency)
        content, reference, target, writer, labels = episode[:5]
        reference_form = episode[5] if use_reference_forms else None
        quantile_count = 2*round(batch_size*quantile_fraction/2)
        shape_count = min(batch_size-quantile_count,2*round(batch_size*shape_fraction/2))
        if quantile_count:
            source_writer, target_writer = quantile_writers(order,labels[:quantile_count],
                                                              episode[-1][:quantile_count],random_train)
            reference[:quantile_count] = bank[source_writer,episode[-1][:quantile_count],None].float()/255
            target[:quantile_count] = normalize_ink(bank[target_writer,labels[:quantile_count],None].float()/255)
            writer[:quantile_count] = -100
        if shape_count:
            section = slice(quantile_count,quantile_count+shape_count)
            target_writer = shape_matched_writers(shape_profile,writer[section],labels[section],
                                                  episode[-1][section],random_train)
            target[section] = normalize_ink(bank[target_writer,labels[section],None].float()/255)
            writer[section] = -100
        if train.get("sharpen_targets", False):
            target = ((target-.50)*2+.50).clamp(0, 1)
        augmentation = train.get("reference_geometry_aug", 0.)
        if augmentation:
            reference, target = augment_reference_geometry(
                reference, target, random_train, augmentation,
            )
        pristine_reference = reference
        if scan_augmentation:
            reference = augment_reference_scan(reference,random_scan,scan_augmentation)
        opt.zero_grad(set_to_none=True)
        box_loss = 0.
        template_info = {} if override_weight else None
        layout_contrast = bool(layout_weight and step%3==0)
        with torch.no_grad():
            teacher_ink = (teacher.generate_in_box(content, teacher.encode_style(pristine_reference, reference_form))[0].sigmoid()
                           if teacher is not None else None)
            if alternates is not None:
                content, distances = alternates.choices(labels, target, random_train,
                                                         train.get("alternate_form_probability", .72))
                ref_ids = episode[-1]
                ref_fit = form_distances(form_description(reference), alternates.description[ref_ids])
                advantage = (distances[:, :1]-distances)*20
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            sdt_features = sdt_style(reference) if sdt_style is not None else None
            style = model.encode_style(reference.contiguous(memory_format=torch.channels_last),
                                       reference_form, sdt_features)
            base_style = style[:,:96]
            fitted = style
            if layout_contrast:
                shared = base_style.reshape(-1,2,96).mean(1).repeat_interleave(2,dim=0)
                fitted = torch.cat((shared,style[:,96:]),dim=1)
                wrong = style[:,96:].reshape(batch_size//2,2,-1).flip(1).flatten(0,1)
                alternate = model.predict_in_box(content,torch.cat((shared,wrong),dim=1))[0]
            output, predicted_box, ridge = model.predict_in_box(
                content.contiguous(memory_format=torch.channels_last), fitted, template_info,
            )
            classes = classification(base_style)
        if predicted_box is not None:
            desired_box = ink_box(target)
            box_loss = 3*F.smooth_l1_loss(predicted_box, desired_box, beta=.1)
            target = remap_box(target, desired_box)
            content = remap_box(content, ink_box(content))
        loss, stats = raster_loss(output, target, train["topology_weight"], train["difference_weight"])
        if quantile_count or shape_count:
            writer_loss = F.cross_entropy(classes.float(),writer,reduction="sum")/(writer>=0).sum().clamp_min(1)
        else:
            writer_loss = F.cross_entropy(classes.float(), writer)
        loss = loss+train["writer_weight"]*writer_loss+box_loss
        if template_info is not None:
            loss = loss+override_weight*content_override_loss(output,target,template_info["support"])
        if layout_contrast:
            loss = loss+layout_weight*reference_layout_loss(output,alternate,target)
        if style_supervisor is not None:
            samples = slice(0,min(24,len(output)))
            with torch.no_grad():
                original = pristine_reference[samples]
                observed = remap_box(normalize_ink(original),ink_box(original))
                source_style = style_supervisor(observed)
                expected_style = style_supervisor(target[samples])
            generated_style = style_supervisor.encode_ink(output[samples].float().sigmoid())
            loss = loss+supervision_weight*sdt_style_pair_loss(generated_style,expected_style,source_style)
        if scan_augmentation and scan_weight:
            original_features = sdt_style(pristine_reference) if sdt_style is not None else None
            anchor_style = model.encode_style(pristine_reference,reference_form,original_features)
            loss = loss+scan_weight*F.smooth_l1_loss(base_style.float(),anchor_style[:,:96].float(),beta=.5)
        if selector is not None:
            predicted = selector(base_style.detach().float(), ref_fit, alternates.available[ref_ids],
                                 alternates.description[labels])
            available = alternates.available[labels]
            absolute = F.smooth_l1_loss(predicted[available], advantage[available], beta=.25)
            both = available[::2] & available[1::2]
            paired = F.smooth_l1_loss((predicted[::2]-predicted[1::2])[both],
                                      (advantage[::2]-advantage[1::2])[both], beta=.18)
            loss = loss+.40*absolute+.20*paired
        if teacher_weight:
            # Constrain the established core more than its soft fringe. Geometry
            # supervision can still change uncertain links and narrow the edge.
            core_weight = .2+.8*(2*(teacher_ink-.5).abs())
            loss = loss + teacher_weight*((output.float().sigmoid()-teacher_ink).abs()*core_weight).mean()
        if response_weight:
            real_pairs = (writer[::2] >= 0) & (writer[1::2] >= 0)
            response = reference_response_loss(output, teacher_ink, target, real_pairs, response_gain)
            loss = loss+response_weight*response
        if projection_anchor_weight:
            drift = sum((parameter-original).square().mean() for parameter, original in projection_anchor)
            loss = loss+projection_anchor_weight*drift
        if ridge is not None:
            target_line = observed_centerlines(target)
            loss = loss+train.get("geometry_weight", .7)*sharpen_geometry(
                output, target, ridge, target_line,
            )
            if topology_pair_weight:
                topology_pair = writer_topology_loss(output, ridge, target, target_line)
                loss = loss+topology_pair_weight*topology_pair
            if trace_pair_weight:
                trace_loss, trace_assignment = trace_pair_loss(output, target_line)
                loss = loss+trace_pair_weight*trace_loss
        if author is not None:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                with torch.no_grad():
                    reference_identity = author(reference, reference_form)
                    actual_identity = author(target, content, aligned=predicted_box is not None,
                                             framing=desired_box if predicted_box is not None else None)
                output_identity = author(output.float().sigmoid(), content, aligned=predicted_box is not None,
                                         framing=predicted_box)
            author_loss = reference_preference(output_identity, reference_identity)
            author_loss += .4*(1-(output_identity*actual_identity).sum(1)).mean()
            loss = loss+author_weight*author_loss
        junction_weight = train.get("junction_weight", 0.)
        if junction_weight:
            loss = loss+junction_weight*junction_loss(output, target)
        if scorer is not None:
            recognition = 24*scorer(output.float().sigmoid())@class_weights.T
            known = target_classes[labels]
            semantic = F.cross_entropy(recognition, known, ignore_index=-1, reduction="sum")
            loss = loss+train.get("content_weight", .10)*semantic/(known >= 0).sum().clamp_min(1)
        if adversarial_weight and step >= train.get("adversarial_start", 500):
            prob = output.float().sigmoid()
            critic.requires_grad_(True)
            opt_critic.zero_grad(set_to_none=True)
            real_score = critic(content, target)[-1]
            fake_score = critic(content, prob.detach())[-1]
            (F.relu(1-real_score).mean()+F.relu(1+fake_score).mean()).backward()
            opt_critic.step()
            critic.requires_grad_(False)
            fake_features = critic(content, prob)
            real_features = critic(content, target)
            loss = loss - adversarial_weight*fake_features[-1].mean()
            loss = loss + .15*sum(F.l1_loss(a, b) for a, b in
                                   zip(fake_features[:-1], real_features[:-1]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0:
            topology_note = f"  writer topology {float(topology_pair.detach()):.3f}" if topology_pair_weight else ""
            trace_note = f"  trace assignment {float(trace_assignment):.1%}" if trace_pair_weight else ""
            response_note = f"  reference teacher {float(response.detach()):.4f}" if response_weight else ""
            pair_note = f"  consistent trait pairs {float(torch.stack(trait_proportion).mean()):.1%}" if trait_proportion else ""
            trait_proportion.clear()
            print(f"{step:5d} loss {float(loss.detach()):.3f}  "
                  f"topology {float(stats['topology'].detach()):.3f}  "
                  f"writer {float(writer_loss.detach()):.3f}{topology_note}{pair_note}{trace_note}{response_note}", flush=True)
        if step == train["steps"] or step % train["validate_every"] == 0:
            model.eval()
            with torch.no_grad():
                validation = torch.Generator(device=device).manual_seed(config["seed"]+1)
                losses, swapped_losses, recognized, author_matches = [], [], [], []
                for _ in range(train["validation_batches"]):
                    episode = sample_batch(
                        bank[split:], forms, train["batch_size"], validation, return_labels=True,
                        reference_forms=use_reference_forms,
                    )
                    content, reference, target, _, labels = episode[:5]
                    features = sdt_style(reference) if sdt_style is not None else None
                    style = model.encode_style(reference, episode[5] if relative else None, features)
                    prediction = model.decode(content, style)
                    swapped = prediction.reshape(-1, 2, *prediction.shape[1:]).flip(1).flatten(0, 1)
                    losses.append(raster_loss(prediction, target, train["topology_weight"],
                                              train["difference_weight"])[0])
                    swapped_losses.append(raster_loss(swapped, target, train["topology_weight"],
                                                      train["difference_weight"])[0])
                    if scorer is not None:
                        predictions = (scorer(prediction.sigmoid())@class_weights.T).argmax(1)
                        actual = target_classes[labels]
                        if (actual >= 0).any():
                            recognized.append((predictions == actual).sum()/(actual >= 0).sum())
                    if author is not None:
                        ref = author(reference, episode[5])
                        pred = author(prediction.sigmoid(), content)
                        alternative = ref.reshape(-1, 2, ref.shape[1]).flip(1).flatten(0, 1)
                        author_matches.append(((pred*ref).sum(1) > (pred*alternative).sum(1)).float().mean())
                score = float(torch.stack(losses).mean())
                swapped_score = float(torch.stack(swapped_losses).mean())
                accuracy = float(torch.stack(recognized).mean()) if recognized else None
                author_accuracy = float(torch.stack(author_matches).mean()) if author_matches else None
                selection = score+.6*(1-accuracy) if accuracy is not None else score
                if author_accuracy is not None:
                    selection += .35*(1-author_accuracy)
            payload = {"format_version": 1, "kind": "ink_transfer", "model": model.state_dict(),
                       "config": config, "step": step, "validation_loss": score,
                       "swapped_loss": swapped_score, "recognition": accuracy, "train_writers": writers[:split],
                       "author_preference": author_accuracy,
                       "validation_writers": writers[split:], "characters": codes}
            if sdt_style is not None:
                payload["sdt_style_sha256"] = sdt_style.digest
            if selector is not None:
                payload["content_selector"] = selector.state_dict()
                payload["content_form_names"] = alternates.names
            atomic_checkpoint(directory/"latest.pt", payload)
            if selection < best:
                best = selection
                atomic_checkpoint(directory/"best.pt", payload)
            print(f"Validation {step}: paired {score:.4f}, swapped {swapped_score:.4f}, "
                  f"recognition {accuracy}, author {author_accuracy}", flush=True)
    return directory/"best.pt"


def shared_diffusion_input(clean: torch.Tensor, generator: torch.Generator, proportion: float,
                           minimum_time: float, *, mix_targets: bool = True
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Give selected adjacent author pairs the same noisy image and two distinct clean targets."""
    size = len(clean) // 2
    device = clean.device
    shared = torch.rand(size, device=device, generator=generator) < proportion
    pair_time = torch.rand(size, device=device, generator=generator)
    pair_time = torch.where(shared, minimum_time+(1-minimum_time)*pair_time, pair_time)
    time = pair_time.repeat_interleave(2)
    alpha, sigma = (weight[:, None, None, None] for weight in noise_weights(time))
    noise = torch.randn((size, *clean.shape[1:]), device=device, generator=generator).repeat_interleave(2, 0)
    common = clean.reshape(size, 2, *clean.shape[1:]).mean(1).repeat_interleave(2, 0)
    share_mask = shared.repeat_interleave(2)[:, None, None, None]
    origin = torch.where(share_mask, common, clean) if mix_targets else clean
    noisy = alpha*origin+sigma*noise
    # DDIM reconstructs clean as alpha * noisy - sigma * velocity.
    velocity = (alpha*noisy-clean)/sigma
    return noisy, velocity, time, share_mask.flatten()


def diffusion_reference_loss(correct: torch.Tensor, swapped: torch.Tensor, clean: torch.Tensor,
                             time: torch.Tensor, selected: torch.Tensor, margin: float) -> torch.Tensor:
    """Reward movement toward the correct author's form under an identical noisy glyph."""
    _, sigma = noise_weights(time)
    clean_difference = clean-clean.reshape(-1, 2, *clean.shape[1:]).flip(1).flatten(0, 1)
    estimate_difference = sigma[:, None, None, None]*(swapped.float()-correct.float())
    # Compare coarse ink structure to reduce sensitivity to individual edge pixels.
    expected = F.avg_pool2d(clean_difference, 5, stride=2, padding=2).flatten(1)
    observed = F.avg_pool2d(estimate_difference, 5, stride=2, padding=2).flatten(1)
    projection = (expected*observed).sum(1)/expected.square().sum(1).clamp_min(5.)
    penalty = (margin-projection).clamp_min(0)
    return (penalty*selected).sum()/selected.sum().clamp_min(1)


def train_diffusion(config: dict, device: torch.device) -> Path:
    """Train a velocity denoiser and select on unseen-writer raster reconstruction."""
    from ..common.config import seed_everything
    seed_everything(config["seed"])
    train = config["training"]
    paired_inputs = train.get("paired_diffusion_inputs", False)
    pair_proportion = float(train.get("shared_noise_proportion", 0.))
    minimum_time = float(train.get("shared_noise_minimum_time", .50))
    mix_targets = train.get("mix_shared_noise_targets", True)
    margin_weight = float(train.get("diffusion_reference_loss_weight", 0.))
    margin = float(train.get("diffusion_reference_margin", .18))
    rarity = float(train.get("rare_target_weight", 1.))
    rare_lower = float(train.get("rare_target_lower_quantile", .78))
    rare_upper = float(train.get("rare_target_upper_quantile", .97))
    neighbors = int(train.get("rare_target_neighbors", 8))
    if not 0 <= pair_proportion <= 1 or not 0 < minimum_time < 1:
        raise ValueError("Shared-noise proportion must be in [0, 1] and minimum time in (0, 1)")
    if margin_weight < 0 or (margin_weight and (not paired_inputs or pair_proportion <= 0 or not 0 < margin <= 1)):
        raise ValueError("Diffusion reference loss requires paired inputs, selected pairs and a margin in (0, 1]")
    if not np.isfinite(rarity) or rarity < 1 or not 0 <= rare_lower < rare_upper <= 1 or neighbors < 1:
        raise ValueError("Invalid rare target sampling weight, quantiles or neighbor count")
    directory = Path(config["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    glyphs, canonical, writers, codes, presence = build_diffusion_bank(config)
    bank = torch.from_numpy(glyphs).to(device)
    forms = torch.from_numpy(canonical).to(device)
    split = len(writers)-config["data"]["validation_writers"]
    training_presence = validation_presence = None
    if presence is not None:
        training_presence, validation_presence = torch.as_tensor(presence, device=device).split((split, len(writers)-split))
        print(f"Raster coverage: {int(presence.sum()):,}/{presence.size:,} available writer/character pairs", flush=True)
    training_weights = None
    if rarity > 1:
        available = training_presence
        if available is None:
            available = torch.ones(bank[:split].shape[:2], dtype=torch.bool, device=device)
        training_weights = rare_target_weights(bank[:split], available, rarity, neighbors, rare_lower, rare_upper)
        print(f"Rare target weight {rarity:g} applied to {int((training_weights > 1).sum()):,} available forms", flush=True)
    model = InkDiffusion().to(device=device, memory_format=torch.channels_last)
    if train.get("diffusion_warm_start"):
        initial = load_checkpoint(train["diffusion_warm_start"])
        if initial.get("kind") != "ink_diffusion":
            raise ValueError("Diffusion warm start requires an ink diffusion checkpoint")
        model.load_state_dict(initial["model"])
    classifier = torch.nn.Linear(96, split).to(device)
    optimizer = torch.optim.AdamW([*model.parameters(), *classifier.parameters()], lr=train["lr"])
    rng = torch.Generator(device=device).manual_seed(config["seed"])
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best = float("inf")
    for step in range(1, train["steps"]+1):
        model.train()
        content, reference, target, writer = sample_batch(
            bank[:split], forms, train["batch_size"], rng, availability=training_presence, target_weights=training_weights,
        )
        target_box = ink_box(target)
        target = remap_box(target, target_box)
        # Sharpen the antialiased ink field before noising. This separates bridges
        # from background more clearly than averaging several plausible outputs.
        clean = 2*((target-.45)*1.65+.5).clamp(0, 1)-1
        aligned_content = remap_box(content, ink_box(content))
        if paired_inputs:
            noisy, velocity, t, shared = shared_diffusion_input(
                clean, rng, pair_proportion, minimum_time, mix_targets=mix_targets,
            )
        else:
            t = torch.rand(len(content), device=device, generator=rng)
            alpha, sigma = (x[:, None, None, None] for x in noise_weights(t))
            noise = torch.randn(clean.shape, device=device, generator=rng)
            noisy = alpha*clean+sigma*noise
            velocity = alpha*noise-sigma*clean
        style_mask = torch.rand((len(content), 1), device=device, generator=rng) >= .15
        if paired_inputs:
            style_mask = style_mask | shared[:, None]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            style = model.encode_style(reference)
            predicted_box = model.placement(content, style)
            predicted = model.denoise(noisy, aligned_content, style*style_mask, t)
            if margin_weight:
                wrong_style = style.reshape(-1, 2, style.shape[-1]).flip(1).flatten(0, 1)
                swapped = model.denoise(noisy, aligned_content, wrong_style, t)
            writer_logits = classifier(style)
        mse = ((predicted.float()-velocity).square()*(1+.55*target)).mean()
        position = F.smooth_l1_loss(predicted_box, target_box, beta=.10)
        identity = F.cross_entropy(writer_logits.float(), writer)
        loss = mse+2*position+train["writer_weight"]*identity
        if margin_weight:
            reference_loss = diffusion_reference_loss(predicted, swapped, clean, t, shared, margin)
            loss = loss+margin_weight*reference_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            contrast = f"  reference {float(reference_loss.detach()):.4f}" if margin_weight else ""
            print(f"{step:5d} denoising {float(mse.detach()):.4f}  "
                  f"position {float(position.detach()):.4f}  style {float(identity.detach()):.3f}{contrast}",
                  flush=True)
        if step == train["steps"] or step % train["validate_every"] == 0:
            model.eval()
            with torch.no_grad():
                validation = torch.Generator(device=device).manual_seed(config["seed"]+1)
                aligned_losses, swapped_losses = [], []
                for i in range(train["validation_batches"]):
                    content, reference, target, _ = sample_batch(
                        bank[split:], forms, 24, validation, availability=validation_presence,
                    )
                    style = model.encode_style(reference)
                    swapped = style.reshape(-1, 2, style.shape[-1]).flip(1).flatten(0, 1)
                    prediction = model.decode(content, style, seed=31+i)
                    wrong = model.decode(content, swapped, seed=31+i)
                    aligned_losses.append(raster_loss(prediction, target, .3, .45)[0])
                    swapped_losses.append(raster_loss(wrong, target, .3, .45)[0])
            score = float(torch.stack(aligned_losses).mean())
            swapped_score = float(torch.stack(swapped_losses).mean())
            payload = {"format_version": 1, "kind": "ink_diffusion", "model": model.state_dict(),
                       "config": config, "step": step, "validation_loss": score,
                       "swapped_loss": swapped_score, "train_writers": writers[:split],
                       "validation_writers": writers[split:], "characters": codes}
            atomic_checkpoint(directory/"latest.pt", payload)
            if score < best:
                best = score
                atomic_checkpoint(directory/"best.pt", payload)
            print(f"Validation {step}: paired {score:.4f}, swapped {swapped_score:.4f}", flush=True)
    return directory/"best.pt"
