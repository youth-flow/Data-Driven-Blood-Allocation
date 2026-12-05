"""Thin CLI for the independent final real-data experiment."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
for source_root in ("src", "E2E/src", "PTO/src", "wSAA/src", "SAA/src"):
    sys.path.insert(0, str(ROOT / source_root))

from dat_study.experiments.real import main  # noqa: E402


if __name__ == "__main__":
    main()
