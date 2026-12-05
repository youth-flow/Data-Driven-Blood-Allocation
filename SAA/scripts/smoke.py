"""Smoke-check the unconditional SAA estimator."""

from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from saa import predict_saa  # noqa: E402


if __name__ == "__main__":
    print(predict_saa([1.0, 2.0, 3.0], 2, tau=0.5))
