"""Penalized NB2 regression with a log-linear conditional mean."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from scipy.stats import nbinom


def demand_counts(demand, unit: float) -> np.ndarray:
    values = np.asarray(demand, dtype=np.float64).reshape(-1)
    unit = float(unit)
    if unit <= 0 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Demand and its unit must be finite, nonnegative, and nonempty")
    scaled = values / unit
    rounded = np.rint(scaled)
    if not np.allclose(scaled, rounded, rtol=0.0, atol=1e-8):
        raise ValueError("L-PTO demand does not lie on the configured unit grid")
    return rounded


def moment_initialization(counts) -> tuple[float, float]:
    values = np.asarray(counts, dtype=np.float64).reshape(-1)
    mean = max(float(values.mean()), 1e-3)
    variance = float(values.var(ddof=1)) if len(values) > 1 else mean
    dispersion = mean * mean / max(variance - mean, mean * 1e-3)
    return mean, max(dispersion, 1e-3)


def _objective(theta, features, counts, l2: float):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(counts, dtype=np.float64)
    intercept, coefficient, log_dispersion = theta[0], theta[1:-1], theta[-1]
    # Elementwise reductions avoid starting a second BLAS/OpenMP runtime when
    # the common experiment process has already imported PyTorch.
    log_mean = intercept + np.sum(x * coefficient[None, :], axis=1)
    dispersion = math.exp(log_dispersion)
    log_total = np.logaddexp(log_dispersion, log_mean)
    log_probability = (
        gammaln(y + dispersion)
        - gammaln(dispersion)
        - gammaln(y + 1.0)
        + dispersion * (log_dispersion - log_total)
        + y * (log_mean - log_total)
    )
    loss = -float(log_probability.mean()) + 0.5 * float(l2) * float(np.sum(coefficient * coefficient))

    mean_share = np.exp(log_mean - log_total)
    score_log_mean = y - (dispersion + y) * mean_share
    score_dispersion = (
        digamma(y + dispersion)
        - digamma(dispersion)
        + log_dispersion
        + 1.0
        - log_total
        - (dispersion + y) * np.exp(-log_total)
    )
    gradient = np.empty_like(theta)
    gradient[0] = -score_log_mean.mean()
    gradient[1:-1] = -np.sum(x * score_log_mean[:, None], axis=0) / len(y) + float(l2) * coefficient
    gradient[-1] = -dispersion * score_dispersion.mean()
    return loss, gradient


@dataclass(frozen=True)
class LinearNB2:
    coefficient: np.ndarray
    dispersion: float
    demand_unit: float
    l2: float

    @classmethod
    def fit(cls, features, demand, settings) -> tuple["LinearNB2", dict]:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 23 or not len(x) or not np.isfinite(x).all():
            raise ValueError("L-PTO requires a finite nonempty 23-dimensional design")
        unit = float(settings["demand_unit"])
        counts = demand_counts(demand, unit)
        if len(counts) != len(x):
            raise ValueError("L-PTO features and demand are misaligned")
        mean, dispersion = moment_initialization(counts)
        initial = np.zeros(x.shape[1] + 2, dtype=np.float64)
        initial[0] = math.log(mean)
        initial[-1] = math.log(dispersion)
        l2 = float(settings["l2"])
        if l2 < 0:
            raise ValueError("L-PTO regularization must be nonnegative")
        bounds = [(-20.0, 20.0)] * (x.shape[1] + 1) + [(-10.0, 15.0)]
        fitted = minimize(
            _objective,
            initial,
            args=(x, counts, l2),
            method="TNC",
            jac=True,
            bounds=bounds,
            options={
                "maxfun": int(settings["max_iter"]),
                "gtol": float(settings["gradient_tolerance"]),
                "ftol": float(settings["function_tolerance"]),
                "xtol": 1e-8,
            },
        )
        if not fitted.success or not np.isfinite(fitted.fun) or not np.isfinite(fitted.x).all():
            raise RuntimeError(f"L-PTO NB2 optimization failed: {fitted.message}")
        model = cls(
            coefficient=fitted.x[:-1].astype(np.float64, copy=True),
            dispersion=float(math.exp(fitted.x[-1])),
            demand_unit=unit,
            l2=l2,
        )
        diagnostics = {
            "converged": True,
            "iterations": int(fitted.nit),
            "function_evaluations": int(fitted.nfev),
            "objective": float(fitted.fun),
            "gradient_norm": float(np.linalg.norm(fitted.jac)),
            "dispersion": model.dispersion,
        }
        return model, diagnostics

    def mean(self, features) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] + 1 != len(self.coefficient) or not np.isfinite(x).all():
            raise ValueError("Invalid L-PTO prediction design")
        log_mean = self.coefficient[0] + np.sum(x * self.coefficient[None, 1:], axis=1)
        mean = np.exp(np.clip(log_mean, -50.0, 50.0))
        if not np.isfinite(mean).all() or (mean <= 0).any():
            raise RuntimeError("L-PTO produced an invalid conditional mean")
        return mean

    def quantiles(self, features, taus) -> np.ndarray:
        mean = self.mean(features)[:, None]
        levels = np.asarray(taus, dtype=np.float64).reshape(1, -1)
        if not levels.size or not np.all((levels > 0) & (levels < 1)):
            raise ValueError("L-PTO quantile levels must lie in (0, 1)")
        probability = self.dispersion / (self.dispersion + mean)
        values = nbinom.ppf(levels, self.dispersion, probability) * self.demand_unit
        if not np.isfinite(values).all() or (values < 0).any():
            raise RuntimeError("L-PTO quantile evaluation failed")
        return np.maximum.accumulate(values, axis=1)

    def state(self) -> dict:
        return {
            "coefficient": self.coefficient.copy(),
            "dispersion": float(self.dispersion),
            "demand_unit": float(self.demand_unit),
            "l2": float(self.l2),
            "input_dimension": 23,
            "distribution": "negative_binomial_nb2",
        }

    @classmethod
    def from_state(cls, state) -> "LinearNB2":
        if state.get("distribution") != "negative_binomial_nb2" or int(state.get("input_dimension", -1)) != 23:
            raise ValueError("Incompatible L-PTO artifact")
        coefficient = np.asarray(state["coefficient"], dtype=np.float64)
        if coefficient.shape != (24,) or not np.isfinite(coefficient).all():
            raise ValueError("Invalid L-PTO coefficients")
        return cls(
            coefficient=coefficient,
            dispersion=float(state["dispersion"]),
            demand_unit=float(state["demand_unit"]),
            l2=float(state["l2"]),
        )
