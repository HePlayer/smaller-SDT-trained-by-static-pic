"""Fit Baseline3 components and export a separate candidate for infer.py."""

import argparse
import hashlib
from pathlib import Path
import shutil
import sys

import torch
import yaml

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))

from infer import load_release
from handwrittenstyletransfer.common.config import atomic_json, load_config, resolve_device, seed_everything
from handwrittenstyletransfer.data.dataset import load_manifest
from handwrittenstyletransfer.training.author import fit_author
from handwrittenstyletransfer.training.catalog import fit_catalog
from handwrittenstyletransfer.training.corpus import select_panels
from handwrittenstyletransfer.training.flow import fit_flow, fit_quality
from handwrittenstyletransfer.training.sdt import atomic_checkpoint, load_checkpoint


STAGES = ("catalog", "flow", "quality", "author")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE / "train.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, default=BASE / "runs/candidate")
    parser.add_argument("--manifest", type=Path, default=BASE / "runs/cache/manifest.json")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--writers", type=int, help="Limit training writers for a smaller experiment")
    parser.add_argument("--characters", type=int, help="Limit shared character counts per stage")
    parser.add_argument("--trajectory-checkpoint", type=Path, help="Optional checkpoint from Baseline1 training")
    parser.add_argument("--raster-checkpoint", type=Path, help="Optional checkpoint from Baseline2 training")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    if (args.writers is not None and args.writers < 3) or (args.characters is not None and args.characters < 2):
        parser.error("Use at least three writers and two characters")
    config, frozen = load_release()
    settings = load_config(args.config)
    if any(settings[key] < 1 for key in ("author_steps", "flow_steps", "quality_pairs", "catalog_budget", "catalog_rank")):
        parser.error("Training steps, sample counts, budget and rank must be positive")
    if settings["flow_writers"] < 3 or settings["flow_characters"] < 2 or not 0 <= settings["author_scan_fraction"] <= 1:
        parser.error("Flow requires at least three writers and two glyphs. Author scan fraction must be in [0, 1].")
    seed = settings["seed"]
    seed_everything(seed)
    torch.set_num_threads(4)
    device = resolve_device(args.device)
    data = (args.data_root or Path(frozen["external_corpus"])).resolve()
    index = load_manifest({"data": {"root": data, "manifest": args.manifest}})
    seed_catalog = load_checkpoint(config["authentic_guides"])
    seed_author = load_checkpoint(config["writer_metric"])
    fit, dev, authors = select_panels(data, index, seed_catalog, seed_author, args.writers, args.characters, seed)
    stages = set(args.stages)
    if args.trajectory_checkpoint:
        config["checkpoint"] = args.trajectory_checkpoint.resolve(strict=True)
        stages.update(("catalog", "flow"))
    if args.raster_checkpoint:
        config["register_to_draft"] = args.raster_checkpoint.resolve(strict=True)
    if "flow" in stages:
        stages.add("quality")

    weights = args.output / "weights"
    weights.mkdir(parents=True, exist_ok=False)
    assets = {key: args.output / asset["snapshot"] for key, asset in frozen["artifacts"].items()}
    replace = {"catalog": "authentic_guides", "flow": "ink_flow", "quality": "ink_quality_selector", "author": "writer_metric"}
    for key in assets.keys() - {replace[name] for name in stages}:
        shutil.copyfile(config[key], assets[key])

    if "catalog" in stages:
        fitted = fit_catalog(fit, assets["checkpoint"], device, settings["catalog_budget"],
                             settings["catalog_rank"], settings["catalog_strength"])
        atomic_checkpoint(assets["authentic_guides"], fitted)
        print(f"Catalog | fitted {len(fitted['targets'])} glyph profiles", flush=True)
    if "flow" in stages:
        flow_panel = fit.sample(settings["flow_writers"], settings["flow_characters"], seed + 1)
        fitted = fit_flow(flow_panel, assets["checkpoint"], device, settings["flow_steps"], seed)
        atomic_checkpoint(assets["ink_flow"], fitted)
    if "quality" in stages:
        fitted = fit_quality(dev, fit, assets["ink_flow"], device, settings["quality_pairs"], seed + 2)
        atomic_json(assets["ink_quality_selector"], fitted)
    if "author" in stages:
        fitted = fit_author(authors, dev, device, settings["author_steps"], seed + 3,
                            settings["author_pair_weight"], settings["author_scan_fraction"])
        atomic_checkpoint(assets["writer_metric"], fitted)

    for key, asset in frozen["artifacts"].items():
        config[key] = asset["snapshot"]
    path = args.output / "baseline3.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    manifest = dict(profile="baseline3-candidate", external_corpus=str(data),
                    config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    artifacts={key: dict(snapshot=asset["snapshot"], sha256=hashlib.sha256(assets[key].read_bytes()).hexdigest())
                               for key, asset in frozen["artifacts"].items()})
    atomic_json(weights / "manifest.json", manifest)
    atomic_json(args.output / "training.json", dict(stages=[stage for stage in STAGES if stage in stages],
                train_writers=list(fit.writers), validation_writers=list(dev.writers), catalog_codes=list(fit.codes),
                author_codes=list(authors.codes), settings=settings))
    print(f"Candidate ready: python infer.py --release-dir {args.output}", flush=True)


if __name__ == "__main__":
    main()
