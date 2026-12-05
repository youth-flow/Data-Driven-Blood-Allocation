"""Smoke-check all E2E public constructors without training."""

from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from e2e import build_e2e_nn, build_e2e_set  # noqa: E402


if __name__ == "__main__":
    print(type(build_e2e_nn(3)).__name__, type(build_e2e_set(3, 3)).__name__)
