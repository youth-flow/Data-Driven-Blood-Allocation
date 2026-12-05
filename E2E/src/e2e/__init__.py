"""Canonical E2E package: L, NN, and permutation-invariant Set."""

from .core import E2ERegressor, SetBackbone, TabularBackbone, pinball_loss
from .linear import fit_linear_e2e
from .nn import build_e2e_nn
from .set import build_e2e_set

__all__ = [
    "E2ERegressor",
    "SetBackbone",
    "TabularBackbone",
    "build_e2e_nn",
    "build_e2e_set",
    "fit_linear_e2e",
    "pinball_loss",
]
