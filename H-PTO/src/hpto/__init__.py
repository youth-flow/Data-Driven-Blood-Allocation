"""Hierarchical patient-level predict-then-optimize demand model."""

from .artifact import HPTOMLEFit
from .data import HPTOPackedData
from .fit import fit_hpto
from .inference import (
    conditional_components,
    sample_packed_path_totals,
    sample_total_from_components,
    simulate_total_demand,
)
from .likelihood import marginal_day_log_likelihood, marginal_log_likelihood
from .model import HierarchicalHurdleNB

__all__ = [
    "HPTOMLEFit",
    "HPTOPackedData",
    "HierarchicalHurdleNB",
    "conditional_components",
    "fit_hpto",
    "marginal_day_log_likelihood",
    "marginal_log_likelihood",
    "sample_packed_path_totals",
    "sample_total_from_components",
    "simulate_total_demand",
]
