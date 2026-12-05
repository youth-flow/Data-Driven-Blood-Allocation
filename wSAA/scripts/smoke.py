"""Smoke-check neighbor wSAA variants."""

from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsaa import fit_predict_kernel, fit_predict_knn  # noqa: E402


if __name__ == "__main__":
    x = np.arange(4.0)[:, None]
    print(fit_predict_knn(x, np.arange(4.0), x[:1], tau=0.5, k=3))
    print(fit_predict_kernel(x, np.arange(4.0), x[:1], tau=0.5, k=3))
