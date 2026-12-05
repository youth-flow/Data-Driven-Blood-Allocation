"""Run the isolated 2019 E2E-Set hyperparameter exploration."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
for source_root in ("src", "E2E/src", "PTO/src", "wSAA/src", "SAA/src"):
    sys.path.insert(0, str(ROOT / source_root))

from dat_study.experiments.e2e_set_tuning import main  # noqa: E402


if __name__ == "__main__":
    main()
