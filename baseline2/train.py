"""Train the separate one-shot raster model using paired same-writer glyphs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch

from handwrittenstyletransfer.common.config import apply_overrides, load_config, resolve_device
from handwrittenstyletransfer.training.raster import build_bank, train_raster


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="train.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    config = apply_overrides(load_config(args.config), args.set)
    if args.cache_only:
        build_bank(config)
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    train_raster(config, resolve_device(args.device))


if __name__ == "__main__":
    main()
