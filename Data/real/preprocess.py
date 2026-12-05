"""Build or export the final three local real-data tables.

This is a thin local entry point.  Raw clinical files remain read-only and are
never uploaded or committed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dat_study.data.preprocessing import main as run_raw_preprocessing  # noqa: E402
from dat_study.data.real import export_real_tables  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "Data" / "real" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "Data" / "real" / "processed")
    parser.add_argument(
        "--from-existing",
        type=Path,
        help="Export an existing study2019_2020 fold instead of rereading raw tables.",
    )
    args = parser.parse_args()
    if args.from_existing is not None:
        export_real_tables(args.from_existing, args.output)
        return
    with tempfile.TemporaryDirectory(prefix="real-preprocess-", dir=ROOT / "Data" / "real") as temporary:
        staging = Path(temporary) / "derived"
        run_raw_preprocessing(
            [
                "--data-root",
                str(args.raw_root.resolve()),
                "--output",
                str(staging),
                "--fold",
                "study2019_2020",
            ]
        )
        export_real_tables(staging / "study2019_2020", args.output)


if __name__ == "__main__":
    main()
