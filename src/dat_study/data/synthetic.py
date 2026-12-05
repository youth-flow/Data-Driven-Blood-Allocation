"""Load the final three independent controlled-MDCEV data splits."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from dat_study.dgp.mdcev import load_split


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class SyntheticDataset:
    train: dict[str, np.ndarray]
    diagnostic: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    metadata: dict[str, dict]
    identity: str
    root: str


def load_synthetic_dataset(directory: str | Path) -> SyntheticDataset:
    root = Path(directory).resolve()
    paths = {name: root / f"{name}.npz" for name in ("train", "diagnostic", "test")}
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("Synthetic data require train.npz, diagnostic.npz, and test.npz")
    loaded = {name: load_split(path) for name, path in paths.items()}
    identity = hashlib.sha256("".join(f"{name}:{_sha256(paths[name])};" for name in sorted(paths)).encode()).hexdigest()
    return SyntheticDataset(
        train=loaded["train"][0],
        diagnostic=loaded["diagnostic"][0],
        test=loaded["test"][0],
        metadata={name: loaded[name][1] for name in loaded},
        identity=identity,
        root=str(root),
    )


__all__ = ["SyntheticDataset", "load_synthetic_dataset"]
