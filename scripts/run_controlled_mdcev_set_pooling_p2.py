"""Run diagnostic-only selection among Sum/Sqrt/Mean DeepSets pooling."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dat_study.controlled_mdcev_pooling_p2 import run_pooling_selection  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "controlled_mdcev_set_pooling_p2.yaml"),
    )
    parser.add_argument("--device", choices=("cuda", "cpu"))
    arguments = parser.parse_args()
    run_pooling_selection(arguments.config, device_override=arguments.device)


if __name__ == "__main__":
    main()
