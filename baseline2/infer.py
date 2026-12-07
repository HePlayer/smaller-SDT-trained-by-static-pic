"""Generate handwriting directly as ink images with Baseline2."""

import argparse
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))

from handwrittenstyletransfer.common.config import resolve_device
from handwrittenstyletransfer.inference.raster import RasterHandwritingGenerator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-character", help="Known label for optional one-shot calibration")
    parser.add_argument("--text", required=True)
    parser.add_argument("--structure-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=BASE / "weights/raster.pt")
    parser.add_argument("--calibration-steps", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=BASE / "runs/inference")
    args = parser.parse_args()
    if args.calibration_steps < 0 or (args.calibration_steps and not args.reference_character):
        parser.error("Calibration requires a known reference label and nonnegative step count")
    generator = RasterHandwritingGenerator(args.checkpoint, resolve_device(args.device), args.structure_dir)
    print(generator.generate(args.reference, args.text, args.output, reference_character=args.reference_character,
                             calibration_steps=args.calibration_steps))


if __name__ == "__main__":
    main()
