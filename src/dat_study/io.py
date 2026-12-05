"""Small, atomic local-artifact helpers shared by both final studies.

The helpers deliberately never print rows, tensors, or checkpoint contents.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _temporary(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def save_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(destination)
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def save_numpy(path: str | Path, value: np.ndarray) -> None:
    destination = Path(path)
    array = np.asarray(value)
    if not array.size or not np.isfinite(array).all():
        raise ValueError("NumPy artifact must be nonempty and finite")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(destination)
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    temporary.replace(destination)


def load_prediction(path: str | Path, days: int) -> np.ndarray:
    value = np.load(Path(path), allow_pickle=False)
    if value.shape != (int(days),) or not np.isfinite(value).all():
        raise ValueError(f"Invalid prediction artifact: {Path(path).name}")
    return np.asarray(value, dtype=np.float64)


def valid_prediction(path: str | Path, days: int) -> bool:
    try:
        load_prediction(path, days)
    except (OSError, ValueError):
        return False
    return True


def save_torch(path: str | Path, value: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(destination)
    torch.save(dict(value), temporary)
    temporary.replace(destination)


def save_frame(path: str | Path, value: pd.DataFrame) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(destination)
    value.to_csv(temporary, index=False)
    temporary.replace(destination)


__all__ = [
    "canonical_hash",
    "load_prediction",
    "read_json",
    "save_json",
    "save_frame",
    "save_numpy",
    "save_torch",
    "sha256",
    "valid_prediction",
]
