"""Canonical weighted-SAA package: kNN, Kernel, and RF."""

from .kernel import adaptive_tricubic_weights, fit_predict_kernel
from .knn import fit_predict_knn
from .quantile import weighted_quantile
from .rf import ForestSpecification, fit_predict_forest

__all__ = [
    "ForestSpecification",
    "adaptive_tricubic_weights",
    "fit_predict_forest",
    "fit_predict_kernel",
    "fit_predict_knn",
    "weighted_quantile",
]
