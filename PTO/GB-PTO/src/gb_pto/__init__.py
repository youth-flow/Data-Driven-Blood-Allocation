"""Gradient-boosted negative-binomial predict-then-optimize baseline."""

from .model import distribution_quantiles, profile_dispersion

__all__ = ["distribution_quantiles", "profile_dispersion"]
