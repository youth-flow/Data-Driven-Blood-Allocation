"""Run the scratch-only final real-data DeepSets experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dat_study.real_deepsets_final import main as final_main  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("prepare", "p1", "p3", "evaluate", "all", "status", "smoke"),
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "real_deepsets_final.yaml"),
    )
    parser.add_argument("--device", choices=("cuda", "cpu"))
    arguments = parser.parse_args()
    forwarded = [arguments.stage, "--config", arguments.config]
    if arguments.device:
        forwarded.extend(("--device", arguments.device))
    final_main(forwarded)


if __name__ == "__main__":
    main()
