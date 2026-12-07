"""Train/inspect the compact trajectory SDT; all hyperparameters live in YAML."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from handwrittenstyletransfer.common.config import apply_overrides, load_config
from handwrittenstyletransfer.training.sdt import build_model, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="train.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", help="Completed-epoch checkpoint to resume")
    parser.add_argument("--inspect", action="store_true", help="Print model parameter counts without reading data")
    parser.add_argument("--smoke-test", action="store_true", help="One tiny real-data epoch, including a six-glyph demo")
    parser.add_argument("--pretrain-only", action="store_true", help="Run/resume content classification only")
    args = parser.parse_args()
    config = apply_overrides(load_config(args.config), args.set)
    if args.inspect:
        model = build_model(config)
        print(model)
        print(model.parameter_counts())
        return
    if args.pretrain_only:
        if args.resume or args.smoke_test:
            parser.error("--pretrain-only uses the content checkpoint automatically; omit --resume/--smoke-test")
        import torch
        from handwrittenstyletransfer.common.config import resolve_device, seed_everything
        from handwrittenstyletransfer.data.dataset import load_manifest
        from handwrittenstyletransfer.training.sdt import pretrain_content
        seed_everything(config["seed"])
        if config["training"]["cpu_threads"] > 0:
            torch.set_num_threads(config["training"]["cpu_threads"])
        device = resolve_device(config["training"]["device"])
        Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)
        pretrain_content(build_model(config).to(device), config, load_manifest(config), device)
        return
    if args.smoke_test:
        config["training"].update(epochs=1, steps_per_epoch=1, batch_size=2,
                                  content_pretrain_epochs=0, log_every=1)
        config["data"]["num_workers"] = 0
        config["output_dir"] = str(Path(config["output_dir"]) / "smoke")
        config["demo"].update(every_epochs=1, max_steps=32, min_steps=2)
    train(config, args.resume)


if __name__ == "__main__":
    main()

