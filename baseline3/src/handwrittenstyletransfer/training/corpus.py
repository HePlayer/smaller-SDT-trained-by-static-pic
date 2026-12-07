"""Writer-disjoint static image inputs for the Baseline3 fitting stages."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import random

import numpy as np
import torch

from ..models.raster import load_ink


@dataclass(frozen=True)
class Panel:
    root: Path
    writers: tuple[str, ...]
    codes: tuple[str, ...]

    def handwriting(self, writer: str, code: str) -> Path:
        return self.root / "StyleDataset/Train" / writer / f"{code}.jpg"

    def printed(self, code: str) -> Path:
        return self.root / "StructDataset" / f"char_{code}.jpg"

    def batch(self, paths: list[Path], device: torch.device) -> torch.Tensor:
        ink = np.stack([read_ink(path) for path in paths])
        return torch.as_tensor(ink, device=device, dtype=torch.float32)[:, None] / 255

    def sample(self, writers: int, characters: int, seed: int) -> "Panel":
        rng = random.Random(seed)
        return Panel(self.root, tuple(sorted(rng.sample(self.writers, min(writers, len(self.writers))))),
                     tuple(sorted(rng.sample(self.codes, min(characters, len(self.codes))))))


@lru_cache(maxsize=8192)
def read_ink(path: Path) -> np.ndarray:
    return load_ink(path, 64)


def select_panels(root: Path, manifest: dict, catalog: dict, author: dict, writer_limit: int | None,
                  character_limit: int | None, seed: int) -> tuple[Panel, Panel, Panel]:
    """Reuse the release's training writers, reserving other Train writers for calibration."""
    index = {writer: set(codes) for writer, codes in manifest["train"].items()}
    fit = sorted(set(catalog["writers"]) & index.keys())
    validation = sorted(index.keys() - set(catalog["writers"]))
    rnd = random.Random(seed)
    if writer_limit is not None:
        fit = sorted(rnd.sample(fit, min(writer_limit, len(fit))))
        validation = sorted(rnd.sample(validation, min(max(2, writer_limit // 4), len(validation))))
    if len(fit) < 3 or len(validation) < 2:
        raise ValueError("Need at least three catalog training writers and two other Train writers")
    common = set.intersection(*(index[w] for w in [*fit, *validation]))
    catalog_codes = sorted(set(catalog["targets"]) & common)
    author_codes = sorted(set(author["train_codes"]) & common)
    if character_limit is not None:
        catalog_codes = sorted(rnd.sample(catalog_codes, min(len(catalog_codes), character_limit)))
        author_codes = sorted(rnd.sample(author_codes, min(len(author_codes), character_limit)))
    if min(len(catalog_codes), len(author_codes)) < 2:
        raise ValueError("Need at least two shared glyphs in both the catalog and author panels")
    return (Panel(root, tuple(fit), tuple(catalog_codes)), Panel(root, tuple(validation), tuple(catalog_codes)),
            Panel(root, tuple(fit), tuple(author_codes)))
