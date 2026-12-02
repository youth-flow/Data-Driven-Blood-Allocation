"""NB2 distribution utilities for GB-PTO."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom


def demand_counts(demand, unit: float) -> np.ndarray:
    """Map exact half-unit demand onto the nonnegative count support."""

    unit = float(unit)
    values = np.asarray(demand, dtype=float).reshape(-1)
    if unit <= 0 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Demand and its unit must be finite and nonnegative")
    scaled = values / unit
    rounded = np.rint(scaled)
    if not np.allclose(scaled, rounded, rtol=0.0, atol=1e-8):
        raise ValueError("Demand does not lie on the configured unit grid")
    return rounded


def nb2_negative_log_likelihood(counts, mean, dispersion: float) -> float:
    """Mean NB2 negative log-likelihood for fixed conditional means."""

    y = np.asarray(counts, dtype=float).reshape(-1)
    mu = np.asarray(mean, dtype=float).reshape(-1)
    r = float(dispersion)
    if (
        y.shape != mu.shape
        or not len(y)
        or not np.isfinite(y).all()
        or not np.isfinite(mu).all()
        or (y < 0).any()
        or (mu <= 0).any()
        or not math.isfinite(r)
        or r <= 0
    ):
        raise ValueError("Invalid NB2 likelihood arguments")
    log_probability = (
        gammaln(y + r)
        - gammaln(r)
        - gammaln(y + 1.0)
        + r * (math.log(r) - np.log(r + mu))
        + y * (np.log(mu) - np.log(r + mu))
    )
    return float(-log_probability.mean())


def profile_dispersion(
    counts,
    mean,
    *,
    minimum: float = 1e-3,
    maximum: float = 1e5,
) -> tuple[float, float]:
    """Profile the single NB2 dispersion parameter by exact likelihood."""

    minimum, maximum = float(minimum), float(maximum)
    if not (0 < minimum < maximum < math.inf):
        raise ValueError("Invalid dispersion bounds")
    y = np.asarray(counts, dtype=float).reshape(-1)
    mu = np.asarray(mean, dtype=float).reshape(-1)
    if (
        y.shape != mu.shape
        or not len(y)
        or not np.isfinite(y).all()
        or not np.isfinite(mu).all()
        or (y < 0).any()
        or not np.allclose(y, np.rint(y), rtol=0.0, atol=1e-8)
        or (mu <= 0).any()
    ):
        raise ValueError("Counts and means must be aligned and positive")

    def objective(log_dispersion):
        return nb2_negative_log_likelihood(y, mu, math.exp(float(log_dispersion)))

    result = minimize_scalar(
        objective,
        method="bounded",
        bounds=(math.log(minimum), math.log(maximum)),
        options={"xatol": 1e-8, "maxiter": 500},
    )
    if not result.success or not math.isfinite(float(result.fun)):
        raise RuntimeError("NB2 dispersion profile likelihood failed")
    candidates = (
        (minimum, objective(math.log(minimum))),
        (float(math.exp(float(result.x))), float(result.fun)),
        (maximum, objective(math.log(maximum))),
    )
    dispersion, nll = min(candidates, key=lambda item: item[1])
    return float(dispersion), float(nll)


def distribution_quantiles(mean, dispersion: float, taus, unit: float) -> np.ndarray:
    """Evaluate ordered NB2 quantiles in original blood units."""

    mu = np.asarray(mean, dtype=float).reshape(-1)
    levels = np.asarray(taus, dtype=float).reshape(-1)
    r, unit = float(dispersion), float(unit)
    if (
        not len(mu)
        or not len(levels)
        or not np.isfinite(mu).all()
        or (mu <= 0).any()
        or not math.isfinite(r)
        or r <= 0
        or not np.all((levels > 0) & (levels < 1))
        or unit <= 0
    ):
        raise ValueError("Invalid NB2 quantile arguments")
    probability = r / (r + mu)
    values = nbinom.ppf(levels[None, :], r, probability[:, None]) * unit
    if not np.isfinite(values).all() or (values < 0).any():
        raise RuntimeError("NB2 quantile evaluation failed")
    return np.maximum.accumulate(values, axis=1)
