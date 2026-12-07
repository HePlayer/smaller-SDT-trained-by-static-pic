"""Fixed-reference demos and trajectory diagnostics."""

from pathlib import Path
import warnings

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .config import atomic_json
from ..data.dataset import handwriting_path, image_tensor, structure_path
from ..inference.decoder import generate_trajectories
from ..geometry.trajectory_render import reference_pen, render_ink
from ..geometry.skeleton import EncodingConfig, encode_cached, prepare_canvas, render_sequence


def font(size: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def sequence_metrics(sequence: np.ndarray) -> dict:
    sequence = np.asarray(sequence)
    endings = np.flatnonzero(sequence[:, 4] > 0.5)
    length = int(endings[0]) if len(endings) else len(sequence)
    coordinates = np.cumsum(sequence[:length, :2], axis=0)
    outside = float((np.abs(coordinates) > 1).any(1).mean()) if length else 0.0
    return {"generated_points": length, "ended_with_eos": bool(len(endings)),
            "outside_canvas_fraction": outside}


@torch.no_grad()
def generate_demo(model: torch.nn.Module, config: dict, manifest: dict,
                  items: list[dict], epoch: int, device: torch.device, *, target_encoder=None) -> Path:
    directory = Path(config["output_dir"]) / "demos" / f"epoch_{epoch:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    encoding = EncodingConfig(**config["encoding"])
    settings = config["demo"]
    references, contents = [], []
    for item in items:
        references.append(image_tensor(handwriting_path(manifest, item["split"], item["writer"],
                        item["reference_code"]), config["data"]["image_size"], encoding))
        contents.append(image_tensor(structure_path(manifest, item["code"]),
                                     config["data"]["image_size"], encoding))
    was_training = model.training
    model.eval()
    # Dedicated RNG: demos never consume training RNG or change its sampling.
    generator = torch.Generator(device=device).manual_seed(config["seed"] + 12345)
    predictions = generate_trajectories(model, torch.stack(references).unsqueeze(1).to(device),
                                 torch.stack(contents).to(device),
                                 max_steps=settings["max_steps"], min_steps=settings["min_steps"],
                                 mode=settings["mode"], temperature=settings["temperature"],
                                 generator=generator, guidance_px=settings.get("guidance_px", 3.))
    size = settings["render_size"]
    cell = size + 12
    top, left = 52, 126
    sheet = Image.new("RGB", (left + 6*cell, top + 5*cell), "#dddddd")
    draw = ImageDraw.Draw(sheet)
    text_font = font(14)
    row_names = ["Reference", "Content", "Real target", "GT trajectory", "Generated"]
    for row, name in enumerate(row_names):
        draw.text((4, top+row*cell+size//2), name, fill="black", font=text_font)
    metadata = []
    for index, (item, prediction) in enumerate(zip(items, predictions)):
        target = handwriting_path(manifest, item["split"], item["writer"], item["code"])
        reference = handwriting_path(manifest, item["split"], item["writer"], item["reference_code"])
        encoded = (target_encoder(target,item["code"]) if target_encoder is not None else
                   encode_cached(target,encoding,config["data"]["trajectory_cache"]))
        if settings["mode"] == "guided":
            generated = render_ink(prediction, size, *reference_pen(reference, encoding, size))
        else:
            generated = render_sequence(prediction, size, settings["line_width"])
        images = [prepare_canvas(reference, encoding)[0],
                  prepare_canvas(structure_path(manifest, item["code"]), encoding)[0],
                  prepare_canvas(target, encoding)[0],
                  render_sequence(encoded["sequence"], size, settings["line_width"]), generated]
        x = left+index*cell
        draw.text((x+3, 4), f"{item['split']} / {item['writer']}", fill="black", font=text_font)
        draw.text((x+3, 25), f"{chr(int(item['code'],16))} U+{item['code']}", fill="black", font=text_font)
        for row, image in enumerate(images):
            sheet.paste(image.convert("RGB").resize((size, size)), (x+6, top+row*cell+6))
        generated.save(directory / f"{item['split']}_{item['writer']}_{item['code']}.png")
        np.savez_compressed(directory / f"{item['split']}_{item['writer']}_{item['code']}.npz",
                            sequence=prediction)
        metadata.append({**item, **sequence_metrics(prediction),
                         "ground_truth_points": len(encoded["sequence"])-1,
                         "ground_truth_source": ("skeleton","numbered","matched_geometry","projected_skeleton")[
                             int(encoded.get("target_source",0))]})
    sheet.save(directory / "grid.png")
    atomic_json(directory / "metadata.json", {"epoch": epoch, "mode": settings["mode"], "items": metadata})
    missing_eos = sum(not item["ended_with_eos"] for item in metadata)
    off_canvas = sum(item["outside_canvas_fraction"] > 0.1 for item in metadata)
    if missing_eos or off_canvas:
        warnings.warn(f"Demo epoch {epoch}: {missing_eos}/6 predictions did not end; "
                      f"{off_canvas}/6 have >10% off-canvas points. Inspect state_up_recall, "
                      "state_end_recall and the GT trajectory row; state_accuracy alone "
                      "can hide an always-down classifier.", RuntimeWarning, stacklevel=2)
    model.train(was_training)
    return directory / "grid.png"

