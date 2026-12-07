"""Generate handwriting with the original compact SDT baseline."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))

from handwrittenstyletransfer.common.config import atomic_json, resolve_device
from handwrittenstyletransfer.data.dataset import character_code, image_tensor
from handwrittenstyletransfer.inference.decoder import generate_trajectories
from handwrittenstyletransfer.geometry.trajectory_render import reference_pen, render_ink
from handwrittenstyletransfer.geometry.skeleton import EncodingConfig, render_sequence
from handwrittenstyletransfer.training.sdt import build_model, load_checkpoint
from handwrittenstyletransfer.common.visualization import font, sequence_metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-character", help="Known reference label for guided layout")
    parser.add_argument("--text", required=True)
    parser.add_argument("--structure-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=BASE / "weights/sdt.pt")
    parser.add_argument("--mode", choices=("mean", "guided", "sample"), default="mean")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=BASE / "runs/inference")
    args = parser.parse_args()

    chars = list(dict.fromkeys(char for char in args.text if not char.isspace()))
    if not chars:
        parser.error("Provide at least one target character")
    saved = load_checkpoint(args.checkpoint)
    config = saved["config"]
    device = resolve_device(args.device)
    torch.set_num_threads(config["training"]["cpu_threads"])
    model = build_model(config).to(device).eval()
    model.load_state_dict(saved["model"])
    encoding = EncodingConfig(**config["encoding"])
    demo = config["demo"]
    structures = args.structure_dir or Path(config["data"]["root"]) / "StructDataset"
    def glyph(char):
        return image_tensor(structures / f"char_{character_code(char)}.jpg",
                            config["data"]["image_size"], encoding)

    reference = image_tensor(args.reference, config["data"]["image_size"], encoding)
    standard = glyph(args.reference_character) if args.mode == "guided" and args.reference_character else None
    random = torch.Generator(device=device).manual_seed(args.seed)
    size = demo["render_size"]
    pen = reference_pen(args.reference, encoding, size) if args.mode == "guided" else None
    args.output.mkdir(parents=True, exist_ok=True)
    grid = Image.new("L", (min(8, len(chars)) * size, ((len(chars) + 7) // 8) * (size + 24)), 255)
    draw = ImageDraw.Draw(grid)
    items = []
    for begin in range(0, len(chars), 8):
        batch = chars[begin:begin+8]
        content = torch.stack([glyph(char) for char in batch]).to(device)
        styles = reference[None, None].expand(len(batch), -1, -1, -1, -1).to(device)
        forms = standard[None].expand_as(content).to(device) if standard is not None else None
        sequences = generate_trajectories(model, styles, content, mode=args.mode, max_steps=demo["max_steps"],
                                          min_steps=demo["min_steps"], temperature=.7, generator=random,
                                          reference_forms=forms)
        for index, (char, seq) in enumerate(zip(batch, sequences, strict=True), begin):
            code = character_code(char)
            image = render_ink(seq, size, *pen) if pen else render_sequence(seq, size, demo["line_width"])
            image.save(args.output / f"{code}.png")
            np.savez_compressed(args.output / f"{code}.npz", sequence=seq)
            x, y = (index % 8) * size, (index // 8) * (size + 24)
            draw.text((x + 4, y + 2), f"{char} {code}", fill=0, font=font(14))
            grid.paste(image, (x, y + 24))
            items.append(dict(character=char, code=code, **sequence_metrics(seq)))
    grid.save(args.output / "grid.png")
    atomic_json(args.output / "metadata.json", dict(baseline="baseline1", mode=args.mode, items=items))
    print(args.output / "grid.png")


if __name__ == "__main__":
    main()
