"""Run the final standalone controlled-MDCEV experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
for source_root in ("src", "E2E/src", "PTO/src", "wSAA/src", "SAA/src"):
    sys.path.insert(0, str(ROOT / source_root))

from dat_study.experiments.synthetic import main as synthetic_main  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "train", "evaluate", "all", "status"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "synthetic.yaml"))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    forwarded = [args.stage, "--config", args.config]
    if args.device:
        forwarded.extend(("--device", args.device))
    if args.smoke:
        forwarded.append("--smoke")
    synthetic_main(forwarded)


if __name__ == "__main__":
    main()
