"""Public one-shot API for scanned references and arbitrary available glyphs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageDraw

from .catalog import (
    AuthenticFormSelector, REFERENCE_SHAPE_COST_LIMIT, REFERENCE_SHAPE_SHORTLIST, REFERENCE_SHAPE_WEIGHT,
)
from ..common.config import atomic_json, resolve_device
from ..data.dataset import character_code, image_tensor
from .decoder import encode_guide_geometry, generate_trajectories
from .guide_render import read_guide_ink, render_guide_ink
from ..geometry.trajectory_render import reference_pen, render_ink
from .layout import DraftRegistration, ReferenceLayout, match_reference_ink
from .flow import (InkQualitySelector, PairedInkFlow, apply_ink_flow, apply_selected_ink_flow, read_aligned_ink,
                       recover_ink_edges)
from ..geometry.ink_shape import stroke_stats
from ..geometry.skeleton import EncodingConfig, prepare_canvas, render_sequence
from ..training.sdt import build_model, load_checkpoint
from ..common.visualization import font, sequence_metrics


SCAN_LAYOUT_WEIGHT = .25
SCAN_PEN_FACTOR = .875
INK_FLOW_SAMPLING = ("cubic", "bounded-cubic", "contrast-guard")


def save_inference_grid(output, tiles, items, size):
    columns = min(8, len(tiles))
    rows = (len(tiles)+columns-1)//columns
    sheet = Image.new("RGB", (columns*size, rows*(size+24)), "white")
    drawing = ImageDraw.Draw(sheet)
    face = font(14)
    for index,(tile,item) in enumerate(zip(tiles,items,strict=True)):
        x,y = (index % columns)*size, (index//columns)*(size+24)
        sheet.paste(tile,(x,y+24))
        drawing.text((x+4,y+2),f"{item['character']} {item['code']}",font=face,fill="black")
    sheet.save(output/"grid.png")


def acceptable_guide_output(candidate: Image.Image, incumbent: Image.Image) -> bool:
    """Keep the tested width and edge-contrast margins for a proposed guide change."""
    before,after = [stroke_stats(1.-np.asarray(frame,dtype=np.float32)/255.) for frame in (incumbent,candidate)]
    return after['width_px']<=before['width_px']+.20 and after['edge_contrast']>=before['edge_contrast']-.015


class HandwritingGenerator:
    def __init__(self, checkpoint: str | Path, device="auto", structure_dir=None, *, authentic_catalog=None,
                 ink_flow_checkpoint=None, ink_quality_selector=None, data_root=None):
        self.device = resolve_device(device)
        saved = load_checkpoint(checkpoint)
        self.config = saved["config"]
        if self.config["training"]["cpu_threads"] > 0:
            torch.set_num_threads(self.config["training"]["cpu_threads"])
        self.model = build_model(self.config).to(self.device)
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.encoding = EncodingConfig(**self.config["encoding"])
        data_root = Path(data_root or self.config["data"]["root"])
        self.structure_dir = Path(structure_dir) if structure_dir else data_root / "StructDataset"
        self.checkpoint_epoch = saved["epoch"]
        self.authentic_guides = None
        self.ink_flow = None
        self.ink_flow_checkpoint = ink_flow_checkpoint
        self.ink_quality_selector_path = ink_quality_selector
        self.ink_quality_selector = None
        if ink_quality_selector is not None and ink_flow_checkpoint is None:
            raise ValueError("Ink quality selection requires an ink flow checkpoint")
        if authentic_catalog is not None:
            self.authentic_guides = AuthenticFormSelector(authentic_catalog, checkpoint, data_root,
                                                          self.device, sdt_model=self.model)
            self.guide_parameter_count = sum(p.numel() for p in self.model.parameters())+self.authentic_guides.coefficient_count
            if ink_flow_checkpoint is not None:
                flow_saved = load_checkpoint(ink_flow_checkpoint)
                if (flow_saved.get('kind')!='sdt_paired_ink_flow' or
                        flow_saved.get('sdt_sha256')!=self.authentic_guides.supervisor.digest):
                    raise ValueError("Ink flow checkpoint does not match the SDT checkpoint")
                self.ink_flow = PairedInkFlow().to(self.device).eval()
                self.ink_flow.load_state_dict(flow_saved['weights'])
                self.guide_parameter_count += sum(p.numel() for p in self.ink_flow.parameters())
                if ink_quality_selector is not None:
                    self.ink_quality_selector = InkQualitySelector.load(ink_quality_selector,ink_flow_checkpoint)
                    self.guide_parameter_count += (self.ink_quality_selector.scale.size
                                                   +self.ink_quality_selector.weights.size+1)
            if self.guide_parameter_count > 5_000_000:
                raise ValueError(f"Authentic guidance exceeds the 5M parameter budget ({self.guide_parameter_count:,})")
        elif ink_flow_checkpoint is not None:
            raise ValueError("Ink flow requires an authentic handwriting guide catalog")

    @torch.no_grad()
    def generate(self, reference: str | Path, text: str, output_dir: str | Path,
                 mode="guided", temperature=0.7, seed=42, max_steps=None,
                 min_steps=None, line_width=None, batch_size=8, guidance_px=None, *,
                 reference_character: str | None = None, ink_gray: int | None = None,
                 guide_ink: bool = False, scan_layout: bool = False, ink_flow_sampling: str = "cubic",
                 draft_directory: Path | None = None,
                 recover_edges: bool = False, guide_overrides: dict[str, Path | None] | None = None):
        """Use one reference image; return paths to rendered images and metadata.

        Reference label is not required by SDT's original image encoder. `text`
        is resolved through standard glyph images, never through an OCR model.
        """
        characters = list(dict.fromkeys(character for character in text if not character.isspace()))
        if not characters or batch_size < 1:
            raise ValueError("Provide nonempty text and a positive batch_size")
        if line_width is not None and line_width < 1:
            raise ValueError("line_width must be positive")
        if ink_gray is not None and not 0 <= ink_gray < 255:
            raise ValueError("ink_gray must be between 0 and 254")
        if ink_flow_sampling not in INK_FLOW_SAMPLING:
            raise ValueError(f"Unknown ink flow sampling mode: {ink_flow_sampling}")
        if ink_flow_sampling != "cubic" and self.ink_flow is None:
            raise ValueError("Ink flow sampling requires an ink flow checkpoint")
        if ink_flow_sampling != "cubic" and self.ink_quality_selector is not None:
            raise ValueError("An ink quality selector already chooses a sampling method")
        guide_ink = guide_ink or scan_layout or self.ink_flow is not None or recover_edges
        if draft_directory is not None and (mode != "guided" or self.authentic_guides is not None or scan_layout):
            raise ValueError("Generated drafts require guided mode without a candidate catalog or scan layout")
        if guide_ink and self.authentic_guides is None and draft_directory is None:
            raise ValueError("Guide ink requires an authentic catalog or a neural target draft")
        if guide_overrides is not None and self.authentic_guides is None:
            raise ValueError("Guide overrides require an authentic handwriting guide catalog")
        paths = [self.structure_dir / f"char_{character_code(char)}.jpg" for char in characters]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing standard glyph images: {missing}")
        image_size = self.config["data"]["image_size"]
        reference_tensor = image_tensor(reference, image_size, self.encoding)
        reference_form = None
        reference_code = None
        if mode == "guided" and reference_character is not None:
            reference_code = character_code(reference_character)
            printed_reference = self.structure_dir / f"char_{reference_code}.jpg"
            reference_form = image_tensor(printed_reference, image_size, self.encoding).to(self.device)
        guide_paths = None
        if draft_directory is not None:
            guide_paths = [Path(draft_directory) / f"{character_code(c)}.png" for c in characters]
            if not all(path.is_file() for path in guide_paths):
                raise FileNotFoundError("A generated target draft is missing")
        if self.authentic_guides is not None:
            if reference_code is None:
                raise ValueError("Authentic guides require guided decoding and a known reference character")
            codes = [character_code(c) for c in characters]
            if guide_overrides is None:
                guide_paths = self.authentic_guides.select(reference, reference_code, codes)
            else:
                guide_paths = [guide_overrides[code] for code in codes]
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        demo = self.config["demo"]
        if guidance_px is None:
            if self.authentic_guides is None:
                guidance_px = demo.get("guidance_px", 3.0)
            else:
                guidance_px = demo.get("authentic_guidance_px", 1.5)
        size = demo["render_size"]
        steps = demo["max_steps"] if max_steps is None else max_steps
        pen = reference_pen(reference, self.encoding, size) if mode == "guided" else None
        if pen and line_width is not None:
            pen = (line_width, pen[1])
        elif pen and scan_layout:
            pen = (max(.75, SCAN_PEN_FACTOR*pen[0]), pen[1])
        if ink_gray is not None:
            width = pen[0] if pen is not None else (demo["line_width"] if line_width is None else line_width)
            pen = (width,int(ink_gray))
        guide_outline = "sharpen" if pen is not None and pen[1] == 0 else "raw"
        generator = torch.Generator(device=self.device).manual_seed(seed)
        results, tiles = [], []
        donor_reference_forms = {}

        @lru_cache(maxsize=256)
        def flow_ink(path):
            return read_aligned_ink(path,self.device)

        if self.ink_flow is not None:
            flow_reference, flow_form = flow_ink(reference), flow_ink(printed_reference)
        for offset in range(0, len(characters), batch_size):
            batch_paths = paths[offset:offset+batch_size]
            contents = torch.stack([image_tensor(path, image_size, self.encoding) for path in batch_paths]).to(self.device)
            styles = reference_tensor[None, None].repeat(len(batch_paths), 1, 1, 1, 1).to(self.device)
            layout_forms = reference_form[None].expand_as(contents) if reference_form is not None else None
            layout_weights = 1.
            if scan_layout:
                layout_forms = layout_forms.clone()
                layout_weights = np.ones(len(batch_paths))
            guides = None
            if guide_paths is not None:
                guides = contents.clone()
                for i, donor in enumerate(guide_paths[offset:offset+batch_size]):
                    if donor is not None:
                        try:
                            guides[i] = image_tensor(donor, image_size, self.encoding).to(self.device)
                        except (OSError, ValueError):
                            guide_paths[offset+i] = None
                            continue
                        if scan_layout:
                            donor_reference = donor.with_name(f"{reference_code}.jpg")
                            if donor_reference not in donor_reference_forms:
                                try:
                                    donor_reference_forms[donor_reference] = image_tensor(
                                        donor_reference, image_size, self.encoding).to(self.device)
                                except (OSError, ValueError):
                                    donor_reference_forms[donor_reference] = reference_form
                            layout_forms[i] = donor_reference_forms[donor_reference]
                            layout_weights[i] = SCAN_LAYOUT_WEIGHT
            decoded = generate_trajectories(
                self.model, styles, contents, max_steps=steps,
                min_steps=demo["min_steps"] if min_steps is None else min_steps,
                mode=mode, temperature=temperature, generator=generator, guidance_px=guidance_px,
                reference_forms=layout_forms, reference_layout_weights=layout_weights,
                target_guides=guides,separate_overlaps=guides is not None,return_plans=guide_ink,
                preserve_guide_layout=draft_directory is not None)
            predictions, plans = decoded if guide_ink else (decoded, None)
            for index, (char, sequence) in enumerate(zip(characters[offset:offset+batch_size], predictions)):
                code = character_code(char)
                donor = guide_paths[offset+index] if guide_paths is not None else None
                rendered = None
                if plans is not None and plans[index] is not None and donor is not None:
                    limit = min(steps,self.model.max_seq_len)-1
                    budget = min(limit,self.model.max_points or limit)
                    rendered = self._render_guide_ink(donor,guides[index,0].cpu().numpy(),image_size,budget,
                                                      plans[index],sequence,size,pen,guide_outline)
                used_guide_ink = rendered is not None
                if not used_guide_ink:
                    rendered = (render_ink(sequence, size, *pen) if pen else
                                render_sequence(sequence, size, demo["line_width"] if line_width is None else line_width))
                flow_applied = False
                selected_sampling = None
                if self.ink_flow is not None and used_guide_ink:
                    same_glyph = donor.with_name(f"{reference_code}.jpg")
                    try:
                        donor_reference = flow_ink(same_glyph)
                    except OSError:
                        donor_reference = None
                    if donor_reference is not None:
                        if self.ink_quality_selector is None:
                            moved, = apply_ink_flow(self.ink_flow,[rendered],flow_ink(batch_paths[index]),flow_reference,
                                                    donor_reference,flow_form,
                                                    interpolation="cubic" if ink_flow_sampling=="cubic" else "bounded_cubic",
                                                    preserve_contrast=ink_flow_sampling=="contrast-guard")
                            flow_applied = moved is not rendered
                        else:
                            moved,selected_sampling = apply_selected_ink_flow(
                                self.ink_flow,rendered,flow_ink(batch_paths[index]),flow_reference,donor_reference,
                                flow_form,self.ink_quality_selector)
                            flow_applied = selected_sampling!="unwarped" and moved is not rendered
                        rendered = moved
                recovered = False
                if recover_edges and used_guide_ink:
                    sharpened = recover_ink_edges(rendered)
                    recovered = sharpened is not rendered
                    rendered = sharpened
                rendered.save(output / f"{code}.png")
                np.savez_compressed(output / f"{code}.npz", sequence=sequence)
                item = {"character": char, "code": code, "image": str(output/f"{code}.png"),
                        **sequence_metrics(sequence)}
                if donor is not None and draft_directory is None:
                    item["authentic_guide_candidate_writer"] = donor.parent.name
                if scan_layout:
                    item["reference_layout_weight"] = float(layout_weights[index])
                if self.ink_flow is not None:
                    item["ink_flow_applied"] = flow_applied
                if selected_sampling is not None:
                    item["ink_flow_selected_variant"] = selected_sampling
                if recover_edges:
                    item["ink_edges_recovered"] = recovered
                if guide_ink:
                    item["render_mode"] = "guide_ink" if used_guide_ink else "trajectory"
                    if used_guide_ink:
                        item["guide_outline"] = guide_outline
                results.append(item)
                tiles.append(rendered)
        save_inference_grid(output,tiles,results,size)
        report = {"reference": str(Path(reference).resolve()), "checkpoint_epoch": self.checkpoint_epoch,
                  "mode": mode, "guidance_px": guidance_px if mode == "guided" else None,
                  "pen": pen, "temperature": temperature, "seed": seed, "items": results}
        if reference_code is not None:
            report["reference_character_code"] = reference_code
        if self.authentic_guides is not None:
            report["authentic_guides"] = {"catalog":self.authentic_guides.artifact,"parameters":self.guide_parameter_count,
                                          "on_demand_reference_weight":self.authentic_guides.on_demand_reference_weight}
        if scan_layout:
            report["scan_layout"] = True
        if recover_edges:
            report["recover_ink_edges"] = True
        if self.ink_flow is not None:
            report["ink_flow_checkpoint"] = str(self.ink_flow_checkpoint)
            report["ink_flow_sampling"] = "quality-selected" if self.ink_quality_selector is not None else ink_flow_sampling
            if self.ink_quality_selector is not None:
                report["ink_quality_selector"] = str(self.ink_quality_selector_path)
        atomic_json(output / "metadata.json", report)
        return report

    @torch.no_grad()
    def generate_reference_shape(self, reference: str | Path, text: str, output_dir: str | Path,
                                 *, reference_character: str, **settings):
        """Apply the optional same-reference shape ranking with a rendered candidate check."""
        catalog = self.authentic_guides
        if catalog is None or not reference_character or settings.get('mode','guided')!='guided':
            raise ValueError('Reference shape ranking requires authentic guides, guided decoding, and a reference label')
        characters = list(dict.fromkeys(char for char in text if not char.isspace()))
        codes = [character_code(char) for char in characters]
        selected = catalog.reference_shape_choices(reference,reference_character,codes)
        prior = {code:pair[0] for code,pair in zip(codes,selected,strict=True)}
        alternatives = {code:pair[1] for code,pair in zip(codes,selected,strict=True) if pair[1]!=pair[0]}
        parameter_count = self.guide_parameter_count+3
        if parameter_count>5_000_000:
            raise ValueError(f'Reference shape ranking exceeds the 5M parameter budget ({parameter_count:,})')
        output = Path(output_dir)
        common = dict(reference_character=reference_character, **settings)
        report = self.generate(reference,text,output,guide_overrides=prior,**common)
        changed = []
        if alternatives:
            subset = ''.join(char for char,code in zip(characters,codes,strict=True) if code in alternatives)
            with TemporaryDirectory() as temporary:
                second = self.generate(reference,subset,temporary,guide_overrides=alternatives,**common)
                by_code = {item["code"]:item for item in second["items"]}
                for index,previous in enumerate(report["items"]):
                    code = previous["code"]
                    candidate = by_code.get(code)
                    if (candidate is None or not candidate['ended_with_eos']
                            or candidate.get('authentic_guide_candidate_writer')!=alternatives[code].parent.name
                            or (previous.get('render_mode')=='guide_ink' and candidate.get('render_mode')!='guide_ink')):
                        continue
                    old_file,new_file = Path(previous["image"]),Path(candidate["image"])
                    with Image.open(old_file) as old, Image.open(new_file) as new:
                        accepted = acceptable_guide_output(new,old)
                    if not accepted:
                        continue
                    copyfile(new_file,old_file)
                    copyfile(new_file.with_suffix(".npz"),old_file.with_suffix(".npz"))
                    report["items"][index] = {**candidate,"image":str(old_file)}
                    changed.append(code)
        if changed:
            tiles = []
            for item in report["items"]:
                with Image.open(item["image"]) as raster:
                    tiles.append(raster.convert("L"))
            save_inference_grid(output,tiles,report["items"],self.config['demo']['render_size'])
        report["authentic_guides"]["parameters"] = parameter_count
        report["reference_shape_rerank"] = {
            "weight":REFERENCE_SHAPE_WEIGHT,"cost_limit":REFERENCE_SHAPE_COST_LIMIT,
            "shortlist_size":REFERENCE_SHAPE_SHORTLIST,"proposed":list(alternatives),"accepted":changed,
        }
        atomic_json(output/"metadata.json",report)
        return report

    def _render_guide_ink(self, donor, raster, side, budget, plan, sequence, size, pen, outline):
        geometry = encode_guide_geometry(raster,side,budget)
        if not geometry:
            return None
        try:
            guide = read_guide_ink(donor,self.encoding,geometry["sequence"],side,size)
        except (OSError, ValueError):
            return None
        return render_guide_ink(guide,plan,sequence,size,*pen,outline=outline)

    def generate_from_draft(self, reference, text, output_dir, *, draft, reference_character,
                            calibration_steps=25, **settings):
        """Decode a one-shot neural ink prediction into a guided SDT trajectory."""
        if draft.authentic_forms is not None or draft.refiner is not None or draft.is_diffusion:
            raise ValueError("Use a standalone deterministic ink-transfer checkpoint for the draft")
        if settings.get("mode", "guided") != "guided" or self.authentic_guides is not None:
            raise ValueError("Generated drafts require guided decoding without a candidate catalog")
        modules = (self.model, draft.model, draft.sdt_style, draft.encoder, draft.prior)
        count = sum(p.numel() for module in modules if module is not None for p in module.parameters())
        if draft.encoder is not None:
            count += draft.class_centers.numel()
        if count > 5_000_000:
            raise ValueError(f"Draft-guided model exceeds parameter budget: {count:,}")
        with TemporaryDirectory() as directory:
            draft.generate(reference, text, directory, reference_character=reference_character,
                           calibration_steps=calibration_steps)
            if settings.get("guidance_px") is None:
                settings["guidance_px"] = 1.5
            report = self.generate(reference, text, output_dir, reference_character=reference_character,
                                   draft_directory=Path(directory), **settings)
        report["neural_draft"] = dict(checkpoint=str(draft.checkpoint), parameters=count,
                                     calibration_steps=calibration_steps)
        atomic_json(Path(output_dir)/"metadata.json",report)
        return report

    def generate_with_reference_layout(self, reference, text, output_dir, *, generate,
                                       reference_character, strength, **settings):
        """Calibrate the canvas on a reconstruction of the known reference, then export requested glyphs."""
        if not reference_character or settings.get("mode","guided") != "guided":
            raise ValueError("Reference layout requires guided decoding and a known reference character")
        ref_code = character_code(reference_character)
        characters = list(dict.fromkeys(c for c in text if not c.isspace()))
        if not characters:
            raise ValueError("Provide at least one target character")
        output = Path(output_dir)
        output.mkdir(exist_ok=True,parents=True)
        with TemporaryDirectory() as directory:
            report = generate(reference,chr(int(ref_code,16))+"".join(characters),directory,
                              reference_character=reference_character,**settings)
            observed = prepare_canvas(reference,self.encoding)[0]
            with Image.open(Path(directory)/f"{ref_code}.png") as source:
                layout = ReferenceLayout.fit(source,observed.resize(source.size,Image.Resampling.LANCZOS),strength)
            report["reference_layout_strength"] = strength
            return self._export_deformed(report,characters,output,lambda code, image: layout)

    def generate_registered(self, reference, text, output_dir, *, generate, prior, strength, local,
                            reference_character, **settings):
        """Adjust SDT points and ink together toward a second one-shot target prediction."""
        if prior.is_diffusion or any(value is not None for value in (
                prior.authentic_forms, prior.sdt_style, prior.refiner, prior.encoder, prior.prior)):
            raise ValueError("Target registration requires a standalone ink-transfer model")
        characters = list(dict.fromkeys(c for c in text if not c.isspace()))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            report = generate(reference,text,directory/"base",reference_character=reference_character,**settings)
            base_count = (report.get("neural_draft") or report.get("authentic_guides") or
                          {"parameters":sum(p.numel() for p in self.model.parameters())})["parameters"]
            count = base_count + sum(p.numel() for p in prior.model.parameters())
            if count > 5_000_000:
                raise ValueError(f"Registered generator exceeds parameter budget: {count:,}")
            prior.generate(reference,text,directory/"prior")
            def transform(code, image):
                with Image.open(directory/"prior"/f"{code}.png") as guide:
                    return DraftRegistration.fit(image,guide.resize(image.size),strength,local)
            report["draft_registration"] = dict(checkpoint=prior.checkpoint, strength=strength,
                                                local=local, parameters=count)
            return self._export_deformed(report,characters,Path(output_dir),transform)

    @staticmethod
    def _export_deformed(report, characters, output, transform):
        output.mkdir(parents=True,exist_ok=True)
        records = {r["code"]:r for r in report["items"]}
        items, tiles = [], []
        for char in characters:
            code = character_code(char)
            src = Path(records[code]["image"])
            with Image.open(src) as base:
                layout = transform(code, base)
                rendered = layout.image(base)
            with np.load(src.with_suffix(".npz"),allow_pickle=False) as archive:
                sequence = layout.trajectory(archive["sequence"])
            destination = output/f"{code}.png"
            rendered.save(destination)
            np.savez_compressed(destination.with_suffix(".npz"),sequence=sequence)
            items.append({**records[code],"image":str(destination),**sequence_metrics(sequence)})
            tiles.append(rendered)
        report["items"] = items
        save_inference_grid(output,tiles,items,tiles[0].width)
        atomic_json(output/"metadata.json",report)
        return report

    def finish_reference_ink(self, report, output_dir, strength):
        reference = prepare_canvas(report["reference"],self.encoding)[0]
        tiles = []
        for item in report["items"]:
            path = Path(item["image"])
            with Image.open(path) as image:
                rendered = match_reference_ink(image, reference, strength)
            rendered.save(path)
            tiles.append(rendered)
        output = Path(output_dir)
        report["reference_ink_strength"] = strength
        save_inference_grid(output,tiles,report["items"],tiles[0].width)
        atomic_json(output/"metadata.json",report)
        return report

    def apply_writer_displacement(self, report, output_dir, field, strength):
        count = (report.get("draft_registration") or report.get("authentic_guides"))["parameters"]
        count += sum(p.numel() for p in field.metric.parameters())
        if count > 5_000_000:
            raise ValueError(f"Writer-conditioned generation exceeds parameter budget: {count:,}")
        ref_code = report["reference_character_code"]
        def transform(code, image):
            return field.fit(image,report["reference"],ref_code,code,strength,center_pull=0.)
        report["writer_displacement"] = dict(strength=strength, center_pull=0., parameters=count,
                                             metric_checkpoint=field.metric_checkpoint)
        return self._export_deformed(report, [item["character"] for item in report["items"]], Path(output_dir), transform)
