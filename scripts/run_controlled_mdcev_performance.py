"""Command-line entry point for the controlled MDCEV performance study."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
for source in (ROOT / "src", ROOT / "DAT" / "src", ROOT / "SAA" / "wSAA" / "src"):
    sys.path.insert(0, str(source))

from dat_study.controlled_mdcev_runner import main  # noqa: E402


if __name__ == "__main__":
    main()
