"""Canonical PTO package with orthogonal architecture and distribution choices."""

from .core import LocationScalePTO
from .distributions import FAMILIES, distribution_nll, distribution_quantile, transform_target
from .flat import FlatPTO, flat_convolution_quantile, flat_pto_loss
from .linear import LinearPTO, fit_linear_pto
from .nn import build_pto_nn
from .set import build_pto_set

__all__ = [
    "FAMILIES",
    "FlatPTO",
    "LinearPTO",
    "LocationScalePTO",
    "build_pto_nn",
    "build_pto_set",
    "distribution_nll",
    "distribution_quantile",
    "fit_linear_pto",
    "flat_convolution_quantile",
    "flat_pto_loss",
    "transform_target",
]
