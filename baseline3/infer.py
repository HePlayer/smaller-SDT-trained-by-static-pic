"""Generate handwriting with the frozen Baseline3 corpus-guided pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import yaml

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))

from handwrittenstyletransfer.common.config import atomic_json
from handwrittenstyletransfer.inference.raster import RasterHandwritingGenerator
from handwrittenstyletransfer.inference.guided import HandwritingGenerator
from handwrittenstyletransfer.inference.writer_shift import WriterDisplacement


def load_release(directory: Path = BASE) -> tuple[dict, dict]:
    directory = directory.resolve()
    config_path = directory / "baseline3.yaml"
    manifest = json.loads((directory / "weights/manifest.json").read_bytes())
    raw = config_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["config_sha256"]:
        raise ValueError("Baseline3 configuration differs from the frozen release")
    config = yaml.safe_load(raw)
    for key, asset in manifest["artifacts"].items():
        path = directory / asset["snapshot"]
        if config[key] != asset["snapshot"] or hashlib.sha256(path.read_bytes()).hexdigest() != asset["sha256"]:
            raise ValueError(f"Baseline3 asset differs from the frozen release: {path}")
        config[key] = path
    return config, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-character", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--data-root", type=Path, help="Path containing StructDataset and StyleDataset/Train")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--release-dir", type=Path, default=BASE,
                        help="Load a compatible candidate produced by train.py")
    parser.add_argument("--output", type=Path, default=BASE / "runs/inference")
    args = parser.parse_args()
    config, manifest = load_release(args.release_dir)
    data = args.data_root or Path(manifest["external_corpus"])
    if not (data / "StructDataset").is_dir() or not (data / "StyleDataset/Train").is_dir():
        parser.error("Provide --data-root with StructDataset and StyleDataset/Train")
    generator = HandwritingGenerator(config["checkpoint"], args.device, data / "StructDataset",
                                      authentic_catalog=config["authentic_guides"],
                                      ink_flow_checkpoint=config["ink_flow"],
                                      ink_quality_selector=config["ink_quality_selector"], data_root=data)
    generator.authentic_guides.on_demand_reference_weight = config["on_demand_reference_weight"]
    prior = RasterHandwritingGenerator(config["register_to_draft"], generator.device, generator.structure_dir)
    field = WriterDisplacement(data, generator.authentic_guides.writers, config["writer_metric"], generator.device)
    settings = {k: config[k] for k in ("mode", "scan_layout", "ink_gray", "batch_size", "seed", "temperature")}
    report = generator.generate_registered(
        args.reference, args.text, args.output, generate=generator.generate_reference_shape, prior=prior,
        strength=config["registration_strength"], local=config["local_registration"],
        reference_character=args.reference_character, recover_edges=config["recover_ink_edges"], **settings)
    generator.finish_reference_ink(report, args.output, config["reference_ink_strength"])
    generator.apply_writer_displacement(report, args.output, field, config["writer_displacement"])
    report.update(base_profile=manifest["profile"], base_config_sha256=manifest["config_sha256"])
    atomic_json(args.output / "metadata.json", report)
    print(args.output / "grid.png")


if __name__ == "__main__":
    main()
