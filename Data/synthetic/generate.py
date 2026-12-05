"""Generate the final independent controlled-MDCEV data splits."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dat_study.dgp.mdcev import generate_split, save_split  # noqa: E402


SPLITS = {
    "train": (262_144, 2026120201),
    "diagnostic": (16_384, 2026120202),
    "test": (32_768, 2026120203),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Data" / "synthetic" / "generated")
    parser.add_argument("--chunk-days", type=int, default=8192)
    parser.add_argument("--bisection-steps", type=int, default=40)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name, (days, seed) in SPLITS.items():
        target = output / f"{name}.npz"
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
        arrays = generate_split(days, seed, args.chunk_days, args.bisection_steps)
        save_split(
            target,
            arrays,
            {"split": name, "days": days, "seed": seed},
        )


if __name__ == "__main__":
    main()
