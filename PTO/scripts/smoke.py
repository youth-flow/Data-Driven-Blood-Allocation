"""Smoke-check PTO constructors without training."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "E2E" / "src"))
sys.path.insert(0, str(ROOT / "PTO" / "src"))

from pto import build_pto_nn, build_pto_set  # noqa: E402


if __name__ == "__main__":
    print(type(build_pto_nn(3, "normal", 1e-4)).__name__)
    print(type(build_pto_set(3, 3, "lognormal", 1e-4)).__name__)
