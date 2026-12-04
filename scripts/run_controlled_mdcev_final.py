"""Run the frozen DeepSets controlled-MDCEV performance experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dat_study.controlled_mdcev_final import main as final_main  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("plan", "prepare", "import", "wsaa", "neural", "evaluate", "all", "status"),
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "controlled_mdcev_final.yaml"),
    )
    parser.add_argument("--device", choices=("cuda", "cpu"))
    arguments = parser.parse_args()
    forwarded = [arguments.stage, "--config", arguments.config]
    if arguments.device:
        forwarded.extend(("--device", arguments.device))
    final_main(forwarded)


if __name__ == "__main__":
    main()
