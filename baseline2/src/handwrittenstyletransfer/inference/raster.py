"""Raster one-shot inference. Only one reference image is used per generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from .catalog import AUTHENTIC_RASTER_SIDE, AuthenticFormSelector, authentic_raster_fields
from ..common.config import atomic_json
from ..data.dataset import character_code
from ..models.diffusion import InkDiffusion
from .finish import peel_raster_ink
from ..geometry.ink_shape import (
    PenProfile, fitted_pen_profile, fitted_reference_width, link_preference, observed_centerlines, render_crisp,
    sharpen_geometry, stroke_stats,
)
from ..models.recognizer import GlyphEncoder
from .refinement import StochasticInkRefiner
from ..models.raster import InkTransfer, ink_box, load_ink, normalize_ink, raster_loss, remap_box
from ..models.frozen_style import FrozenSDTStyle
from ..geometry.shared_parts import scan_ink, transplant_shared_left
from ..training.sdt import load_checkpoint
from ..common.visualization import font


def ink_to_image(ink: np.ndarray, size: int = 128) -> Image.Image:
    """Render a predicted ink field with a soft foreground edge and white paper."""
    span = np.clip((ink-.38)/.24, 0, 1)
    result = Image.fromarray(np.uint8((1-span)*255+.5))
    return result.resize((size, size), Image.Resampling.BICUBIC)


class RasterHandwritingGenerator:
    def __init__(self, checkpoint: str | Path, device: torch.device,
                 structure_dir: str | Path | None = None,
                 recognizer: str | Path | None = None, prior: str | Path | None = None,
                 refiner: StochasticInkRefiner | None = None, *,
                 authentic_catalog: str | Path | None = None,
                 authentic_sdt: str | Path = "outputs/sdt_64points/best.pt"):
        self.device = device
        self.checkpoint = str(checkpoint)
        torch.set_num_threads(4)
        saved = load_checkpoint(checkpoint)
        kind = saved.get("kind")
        if kind not in {"ink_transfer", "ink_diffusion"}:
            raise ValueError("Expected a raster checkpoint. Use infer.py for SDT checkpoints.")
        data = saved["config"]["data"]
        self.side = data["image_size"]
        self.structure_dir = Path(structure_dir or (Path(data["root"])/"StructDataset"))
        self.step = saved["step"]
        self.is_diffusion = kind == "ink_diffusion"
        # A caller may construct the generator in inference mode. Style
        # calibration still needs ordinary parameters to differentiate its latent.
        with torch.inference_mode(False):
            self.model = (InkDiffusion() if kind == "ink_diffusion" else
                          InkTransfer(**saved["config"].get("model", {})))
            self.model.to(device=device, memory_format=torch.channels_last)
            self.model.load_state_dict(saved["model"])
            self.model.eval().requires_grad_(False)
        self.has_centerline = not self.is_diffusion and self.model.centerline_head is not None
        self.refiner = refiner
        if self.refiner is not None and (not self.has_centerline or not self.model.align_boxes):
            raise ValueError("Stochastic refinement requires a fitted centerline raster model")
        self.sdt_style = None
        if not self.is_diffusion and self.model.sdt_style_adapter is not None:
            self.sdt_style = FrozenSDTStyle(saved["config"]["training"]["sdt_style_checkpoint"], device)
            if self.sdt_style.digest != saved["sdt_style_sha256"]:
                raise ValueError("The frozen SDT checkpoint does not match this raster model")
        self.prior = None
        if prior:
            draft = load_checkpoint(prior)
            draft_configuration = draft["config"].get("model", {})
            if (not self.is_diffusion or draft["kind"] != "ink_transfer"
                    or not draft_configuration.get("align_boxes")
                    or draft_configuration.get("sdt_style_dim")
                    or draft["config"]["data"]["image_size"] != self.side):
                raise ValueError("Refinement requires a box-aligned raster draft model with the same resolution")
            self.prior = InkTransfer(**draft_configuration).to(device).eval()
            self.prior.load_state_dict(draft["model"])
        self.encoder = None
        if recognizer is not None:
            content = load_checkpoint(recognizer)
            if content.get("kind") != "ink_recognition":
                raise ValueError("Expected a glyph identity scorer checkpoint")
            self.encoder = GlyphEncoder().to(device).eval()
            self.encoder.load_state_dict(content["model"])
            self.class_centers = F.normalize(content["head"]["weight"].to(device), dim=-1)
            self.class_ids = {code: i for i, code in enumerate(content["codes"])}
        self.authentic_forms = None
        if authentic_catalog is not None:
            if self.refiner is not None or not self.has_centerline or not self.model.align_boxes:
                raise ValueError("Authentic forms require a box-aligned centerline raster checkpoint")
            self.authentic_forms = AuthenticFormSelector(authentic_catalog, authentic_sdt, data["root"], device)
            modules = (self.model, self.encoder, self.sdt_style, self.authentic_forms.supervisor)
            parameters = sum(p.numel() for module in modules if module is not None for p in module.parameters())
            if self.encoder is not None:
                parameters += self.class_centers.numel()
            self.authentic_parameter_count = parameters+self.authentic_forms.coefficient_count
            if self.authentic_parameter_count > 5_000_000:
                raise ValueError(f"Authentic forms exceed the 5M inference parameter budget ({self.authentic_parameter_count:,})")

    def tensor(self, paths: list[Path]) -> torch.Tensor:
        rasters = np.stack([load_ink(path, self.side) for path in paths])
        return (torch.from_numpy(rasters).to(device=self.device, dtype=torch.float32, non_blocking=True)[:, None]
                .contiguous(memory_format=torch.channels_last))/255

    def reference_style(self, reference: torch.Tensor, code: str | None = None,
                        calibration_steps: int = 0) -> torch.Tensor:
        """Fit the latent to this single reference when its character is known."""
        canonical = None
        if code and not self.is_diffusion and (calibration_steps or self.model.uses_reference_form):
            canonical = self.tensor([self.structure_dir/f"char_{character_code(code)}.jpg"])
        with torch.no_grad():
            if self.is_diffusion:
                initial = self.model.encode_style(reference)
            else:
                features = self.sdt_style(reference) if self.sdt_style is not None else None
                initial = self.model.encode_style(reference, canonical, features)
        if not calibration_steps:
            return initial
        if not code or self.is_diffusion or calibration_steps < 0:
            raise ValueError("Calibration requires a known reference character and a deterministic raster checkpoint")
        target = normalize_ink(reference)
        # Leave both the content and reference encoders fixed. Reusing only this
        # character's observed ink is one-shot, even for author-disjoint evaluation.
        with torch.inference_mode(False), torch.enable_grad():
            canonical = canonical.clone()
            target = target.clone()
            original = initial[:,:96].clone()
            layout = initial[:,96:].clone()
            latent = original.clone().requires_grad_()
            desired_box = ink_box(target)
            optimizer = torch.optim.Adam([latent], lr=.035)
            if self.model.align_boxes:
                target = remap_box(target, desired_box)
            reference_line = observed_centerlines(target) if self.has_centerline else None
            for _ in range(calibration_steps):
                fitted = torch.cat((latent,layout),dim=1) if layout.numel() else latent
                prediction, box, ridge = self.model.predict_in_box(canonical, fitted)
                loss = raster_loss(prediction.expand(2, -1, -1, -1),
                                   target.expand(2, -1, -1, -1), .30, 0.)[0]
                if box is not None:
                    loss = loss+.7*F.smooth_l1_loss(box, desired_box, beta=.10)
                if ridge is not None:
                    loss = loss+.65*sharpen_geometry(prediction, target, ridge, reference_line)
                loss = loss+.15*(latent-original).square().mean()
                optimizer.zero_grad(set_to_none=True)
                latent.grad, = torch.autograd.grad(loss, latent)
                optimizer.step()
        return torch.cat((latent.detach(),layout),dim=1) if layout.numel() else latent.detach()

    @torch.inference_mode()
    def predict(self, content: torch.Tensor, style: torch.Tensor, codes: list[str],
                seed: int = 12, candidates: int = 1, steps: int = 24,
                guidance: float = 1.6, *, reference: torch.Tensor | None = None,
                start_noise: float = .55) -> torch.Tensor:
        """Select an entire sampled glyph by target identity without editing its strokes."""
        if candidates < 1 or (candidates > 1 and (not self.is_diffusion or self.encoder is None)):
            raise ValueError("Multiple candidates require diffusion and a glyph identity scorer")
        latent = style.expand(len(content), -1)
        if not self.is_diffusion:
            return self.model.decode(content, latent).sigmoid()
        draft = None
        if self.prior is not None:
            if reference is None or len(reference) != 1:
                raise ValueError("A learned draft requires one reference image")
            prior_style = self.prior.encode_style(reference).expand(len(content), -1)
            draft = self.prior.generate_in_box(content, prior_style)[0].sigmoid()
        opts = dict(steps=steps, guidance=guidance, initial_ink=draft, start_noise=start_noise)
        first = self.model.decode(content, latent, seed=seed, **opts).sigmoid()
        if candidates == 1:
            return first
        expected = self.encoder(content)
        locations = torch.tensor([self.class_ids.get(code, -1) for code in codes], device=content.device)

        def score(ink):
            embedding = self.encoder(ink)
            similarity = (embedding*expected).sum(1)
            log_probs = (24*embedding @ self.class_centers.T).log_softmax(1)
            identity = log_probs.gather(1, locations.clamp_min(0)[:, None]).squeeze(1)
            return similarity+.06*torch.where(locations >= 0, identity, 0.)

        best = first
        best_score = score(first)
        for index in range(1, candidates):
            candidate = self.model.decode(content, latent, seed=seed+index, **opts).sigmoid()
            current = score(candidate)
            choose = current > best_score
            best = torch.where(choose[:, None, None, None], candidate, best)
            best_score = torch.maximum(current, best_score)
        return best

    @torch.inference_mode()
    def _protect_glyph(self, images: list[Image.Image], metrics: list[dict],
                       ink: np.ndarray, ridge: np.ndarray, width: float | PenProfile,
                       codes: list[str], linking: float
                       ) -> tuple[list[Image.Image], list[dict]]:
        """Recover weak strokes only if the alternative restores the intended glyph."""
        classes = torch.tensor([self.class_ids.get(code, -1) for code in codes], device=self.device)
        if not bool((classes >= 0).any()):
            return images, metrics

        def log_probabilities(batch: list[Image.Image]) -> torch.Tensor:
            pixels = np.stack([np.asarray(glyph.resize((self.side, self.side), Image.Resampling.LANCZOS))
                               for glyph in batch])
            raster = 1-torch.from_numpy(pixels).to(device=self.device, dtype=torch.float32).unsqueeze(1)/255
            return (24*self.encoder(raster)@self.class_centers.T).log_softmax(1)

        base = log_probabilities(images)
        failed = torch.where((classes >= 0) & (base.argmax(1) != classes))[0]
        if not len(failed):
            return images, metrics
        indices = failed.tolist()
        desired = classes[failed]
        options = [render_crisp(ink[index], ridge[index], width, min_ink=cutoff, linking=linking)
                   for cutoff in (.46, .54, .42) for index in indices]
        log_p = log_probabilities([image for image, _ in options])
        scores = log_p.gather(1, desired.repeat(3)[:, None]).squeeze(1).reshape(3, -1)
        correct = (log_p.argmax(1) == desired.repeat(3)).reshape(3, -1)
        scores = scores.masked_fill(~correct, -torch.inf)
        values, chosen = scores.max(0)
        for i, index in enumerate(indices):
            if values[i].isfinite():
                image, stats = options[int(chosen[i])*len(indices)+i]
                images[index] = image
                metrics[index] = {**stats, "recovered_glyph": True}
        return images, metrics

    @torch.inference_mode()
    def transfer_shared_left(self, reference: str | Path, reference_character: str,
                             images: list[Image.Image], codes: list[str], stats: list[dict]
                             ) -> tuple[list[Image.Image], list[dict]]:
        """Transfer a verified shared left part from the one handwritten reference."""
        side = images[0].width
        original = scan_ink(Image.fromarray(255-load_ink(reference, side)))
        reference_code = character_code(reference_character)
        source = load_ink(self.structure_dir/f"char_{reference_code}.jpg", side).astype(np.float32)/255
        candidates = []
        for i, code in enumerate(codes):
            if code == reference_code:
                continue
            form = load_ink(self.structure_dir/f"char_{code}.jpg", side).astype(np.float32)/255
            new_image, match = transplant_shared_left(original, source, images[i], form)
            if new_image is not None:
                candidates.append((i, new_image, match))
        rejected = set()
        if candidates and self.encoder is not None:
            raster = np.stack([255-np.asarray(im.resize((self.side, self.side), Image.Resampling.LANCZOS))
                               for _, im, _ in candidates])
            ink = torch.from_numpy(raster)[:, None].to(self.device, dtype=torch.float32)/255
            predicted = (self.encoder(ink)@self.class_centers.T).argmax(1).tolist()
            for (index, _, _), label in zip(candidates, predicted):
                expected = self.class_ids.get(codes[index])
                if expected is not None and expected != label:
                    rejected.add(index)
        for index, replacement, match in candidates:
            if index not in rejected:
                images[index] = replacement
                stats[index]["shared_left_part"] = match
        return images, stats

    @torch.inference_mode()
    def _recognized_rasters(self,images: list[Image.Image],codes: list[str]) -> list[bool | None]:
        if self.encoder is None or not any(code in self.class_ids for code in codes):
            return [None]*len(codes)
        values = np.stack([1-np.asarray(im.resize((self.side,self.side),Image.Resampling.LANCZOS),dtype=np.float32)/255
                           for im in images])
        raster = torch.from_numpy(values[:,None]).to(self.device)
        names = (self.encoder(raster)@self.class_centers.T).argmax(1).tolist()
        return [label==self.class_ids[code] if code in self.class_ids else None for label,code in zip(names,codes)]

    @torch.inference_mode()
    def render_batch(self, content: torch.Tensor, style: torch.Tensor, codes: list[str],
                     reference_path: str | Path, reference_tensor: torch.Tensor,
                     seed: int = 12, candidates: int = 1, steps: int = 24,
                     guidance: float = 1.6, start_noise: float = .55,
                     crisp: bool | None = None, pen_profile: bool = False, linking: float = 0.,
                     shared_left_reference: str | None = None, *,
                     authentic_paths: list[Path | None] | None = None,
                     ) -> tuple[list[Image.Image], list[dict]]:
        """Render baseline rasters or render the predicted centerline at reference width."""
        crisp = self.has_centerline if crisp is None else crisp
        if self.refiner is not None and not crisp:
            raise ValueError("Stochastic refinement uses centerline rendering")
        if crisp and self.has_centerline:
            if candidates != 1:
                raise ValueError("Multiple candidates require diffusion and a glyph identity scorer")
            width = fitted_pen_profile(reference_path) if pen_profile else fitted_reference_width(reference_path)
            if self.refiner is not None:
                images,metrics = self.refiner.render(self.model,content,style,reference_tensor,codes,width,seed,linking,
                                                       self._recognized_rasters)
            elif authentic_paths is not None and any(path is not None for path in authentic_paths):
                images, metrics = self._render_authentic(content, style, codes, authentic_paths, width, linking)
            else:
                prob, ridge = self.model.decode_geometry(content, style.expand(len(content), -1))
                ink, line = prob[:, 0].cpu().numpy(), ridge[:, 0].cpu().numpy()
                outputs = [render_crisp(a, b, width, linking=linking) for a, b in zip(ink, line)]
                images, metrics = [im for im, _ in outputs], [stats for _, stats in outputs]
                if self.encoder is not None:
                    images, metrics = self._protect_glyph(images, metrics, ink, line, width, codes, linking)
            if shared_left_reference:
                return self.transfer_shared_left(reference_path, shared_left_reference, images, codes, metrics)
            return images, metrics
        pred = self.predict(content, style, codes, seed, candidates, steps, guidance,
                            reference=reference_tensor, start_noise=start_noise)
        return [ink_to_image(g) for g in pred[:, 0].cpu().numpy()], []

    def _render_authentic(self, content: torch.Tensor, style: torch.Tensor, codes: list[str],
                          paths: list[Path | None], width: float | PenProfile, linking: float
                          ) -> tuple[list[Image.Image], list[dict]]:
        logits, boxes, center = self.model.predict_in_box(content, style.expand(len(content), -1))
        if boxes is None or center is None or len(paths) != len(content):
            raise ValueError("Authentic form paths must match a box-aligned centerline batch")
        matched = [(i, path) for i, path in enumerate(paths) if path is not None]
        outputs = {}
        if matched:
            field, lines = authentic_raster_fields([path for _, path in matched], boxes[[i for i, _ in matched]])
            for (i, path), image, line in zip(matched, field, lines):
                raster, stats = render_crisp(image, line, width, linking=linking)
                stats.update(authentic_form_writer=path.parent.name, authentic_form_raster_side=AUTHENTIC_RASTER_SIDE)
                outputs[i] = raster, stats
        fallback = [i for i, path in enumerate(paths) if path is None]
        if fallback:
            field = remap_box(logits[fallback].float().sigmoid(), boxes[fallback], restore=True)[:, 0].cpu().numpy()
            lines = remap_box(center[fallback].float().sigmoid(), boxes[fallback], restore=True)[:, 0].cpu().numpy()
            pictures = [render_crisp(image, line, width, linking=linking) for image, line in zip(field, lines)]
            if self.encoder is not None:
                images, stats = self._protect_glyph([image for image, _ in pictures], [item for _, item in pictures],
                                                    field, lines, width, [codes[i] for i in fallback], linking)
                pictures = list(zip(images, stats))
            outputs.update(zip(fallback, pictures))
        ordered = [outputs[i] for i in range(len(paths))]
        return [image for image, _ in ordered], [stats for _, stats in ordered]

    @torch.inference_mode()
    def generate(self, reference: str | Path, text: str, output: str | Path,
                 batch_size: int = 32, seed: int = 12, candidates: int = 1,
                 steps: int = 24, guidance: float = 1.6, reference_character: str | None = None,
                 calibration_steps: int = 0, start_noise: float = .55,
                 crisp: bool | None = None, pen_profile: bool = False, link_style: bool = False,
                 shared_left_part: bool = False, finish_edges: bool = False) -> Path:
        """Render unique nonspace characters of text with a shared reference."""
        characters = list(dict.fromkeys(c for c in text if not c.isspace()))
        if not characters or batch_size < 1:
            raise ValueError("Nonempty text and a positive batch size are required")
        if shared_left_part and (not self.has_centerline or not reference_character or crisp is False):
            raise ValueError("Shared part transfer requires centerline rendering and the reference character")
        if self.authentic_forms is not None and (not reference_character or crisp is False):
            raise ValueError("Authentic form selection requires a known reference character and centerline rendering")
        codes = [character_code(c) for c in characters]
        targets = [self.structure_dir/f"char_{code}.jpg" for code in codes]
        reference_ink = self.tensor([Path(reference)])
        if float(normalize_ink(reference_ink).max()) < .1:
            raise ValueError("The reference image is blank")
        style = self.reference_style(reference_ink, reference_character, calibration_steps)
        forms = None
        if self.authentic_forms is not None:
            forms = self.authentic_forms.select(reference, character_code(reference_character), codes)
        linking = 0.
        if link_style:
            if not self.has_centerline or not reference_character or crisp is False:
                raise ValueError("Link style requires centerline rendering and the reference character")
            form = self.structure_dir/f"char_{character_code(reference_character)}.jpg"
            linking = link_preference(reference, form)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        rendered = []
        metrics = []
        width_hint = fitted_reference_width(reference) if finish_edges else None
        for index in range(0, len(targets), batch_size):
            content = self.tensor(targets[index:index+batch_size])
            batch_codes = codes[index:index+batch_size]
            images, stats = self.render_batch(
                content, style, batch_codes, reference, reference_ink, seed+index, candidates,
                steps, guidance, start_noise, crisp, pen_profile, linking,
                reference_character if shared_left_part else None,
                authentic_paths=None if forms is None else forms[index:index+batch_size],
            )
            if width_hint is not None:
                finished, updated = [], []
                for offset, image in enumerate(images):
                    before = stroke_stats(1.-np.asarray(image.convert("L"),dtype=np.float32)/255.)
                    narrowed, info = peel_raster_ink(image,width_hint)
                    after = stroke_stats(1.-np.asarray(narrowed.convert("L"),dtype=np.float32)/255.)
                    detail = stats[offset] if stats else {}
                    finished.append(narrowed)
                    updated.append({**detail,**after,"edge_finish":{**info,"original":before}})
                images,stats = finished,updated
            metrics.extend([{"code": code, **data} for code, data in zip(batch_codes, stats)])
            for image, code in zip(images, batch_codes):
                image.save(output/f"{code}.png")
                rendered.append(image)

        ncols = min(8, len(characters))
        grid = Image.new("L", (ncols*128, ((len(characters)-1)//ncols+1)*154), 255)
        draw = ImageDraw.Draw(grid)
        label_font = font()
        for i, (character, image) in enumerate(zip(characters, rendered)):
            x, y = (i % ncols)*128, (i//ncols)*154
            draw.text((x+6, y+3), character, font=label_font, fill=0)
            grid.paste(image, (x, y+26))
        path = output/"grid.png"
        grid.save(path)
        atomic_json(output/"metadata.json", {"reference": str(reference), "characters": characters,
                                             "checkpoint": self.checkpoint,
                                             "training_step": self.step, "seed": seed,
                                             "candidates": candidates, "steps": steps,
                                             "reference_character": reference_character,
                                             "calibration_steps": calibration_steps,
                                             "pen_profile": bool(pen_profile and self.has_centerline and crisp is not False),
                                             "link_preference": linking if link_style else None,
                                             "shared_left_part": shared_left_part,
                                             "stroke_metrics": metrics,
                                             **({"finish_edges":True} if finish_edges else {}),
                                             "draft_start_noise": start_noise if self.prior is not None else None,
                                             **({"stochastic_refinement":{"ranker":self.refiner.ranker_path,
                                                                          "checkpoint":self.refiner.checkpoint}}
                                                if self.refiner is not None else {}),
                                             **({"authentic_forms":{"catalog":self.authentic_forms.artifact,
                                                                    "parameters":self.authentic_parameter_count}}
                                                if self.authentic_forms is not None else {})})
        return path
