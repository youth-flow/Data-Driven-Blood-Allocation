"""Conditional H-PTO simulation without an inventory input."""

from __future__ import annotations

import numpy as np
import torch


def _expit(values):
    values = np.asarray(values, dtype=np.float64)
    result = np.empty_like(values)
    nonnegative = values >= 0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-values[nonnegative]))
    exponential = np.exp(values[~nonnegative])
    result[~nonnegative] = exponential / (1.0 + exponential)
    return result


def conditional_components(fitted, features):
    model = fitted.model("cpu")
    x = torch.as_tensor(np.asarray(features, dtype=np.float64), dtype=torch.float64)
    if x.ndim != 2 or x.shape[1] != fitted.input_dim or not np.isfinite(x.numpy()).all():
        raise ValueError("Invalid H-PTO inference matrix")
    with torch.no_grad():
        hurdle, log_mean = model.fixed_predictors(x)
        dispersion, sigma_hurdle, sigma_amount, correlation = model.distribution_parameters()
    return {
        "hurdle_logit": hurdle.numpy(),
        "log_mean": log_mean.numpy(),
        "dispersion": float(dispersion),
        "sigma_hurdle": float(sigma_hurdle),
        "sigma_amount": float(sigma_amount),
        "correlation": float(correlation),
        "demand_unit": float(fitted.demand_unit),
    }


def sample_total_from_components(components, *, draws, seed, chunk_paths=512):
    """Sample total demand for one fixed patient set using shared day shocks."""

    hurdle = np.asarray(components["hurdle_logit"], dtype=np.float64).reshape(-1)
    log_mean = np.asarray(components["log_mean"], dtype=np.float64).reshape(-1)
    if hurdle.shape != log_mean.shape or not len(hurdle):
        raise ValueError("H-PTO components must describe a nonempty aligned patient set")
    draws, chunk_paths = int(draws), int(chunk_paths)
    if draws <= 0 or chunk_paths <= 0:
        raise ValueError("H-PTO simulation dimensions must be positive")
    r = float(components["dispersion"])
    sigma_p = float(components["sigma_hurdle"])
    sigma_y = float(components["sigma_amount"])
    rho = float(components["correlation"])
    unit = float(components["demand_unit"])
    rng = np.random.default_rng(int(seed))
    result = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, chunk_paths):
        stop = min(draws, start + chunk_paths)
        standard = rng.standard_normal((stop - start, 2))
        hurdle_shock = sigma_p * standard[:, 0]
        amount_shock = sigma_y * (
            rho * standard[:, 0]
            + np.sqrt(max(1.0 - rho**2, 0.0)) * standard[:, 1]
        )
        probability = _expit(hurdle[None, :] + hurdle_shock[:, None])
        positive = rng.random(probability.shape) < probability
        mean = np.exp(
            np.clip(log_mean[None, :] + amount_shock[:, None], -30.0, 30.0)
        )
        success = r / (r + mean)
        shifted = rng.negative_binomial(r, success)
        result[start:stop] = (positive * (shifted + 1.0) * unit).sum(axis=1)
    return result


def simulate_total_demand(fitted, features, *, draws, seed, chunk_paths=512):
    return sample_total_from_components(
        conditional_components(fitted, features),
        draws=draws,
        seed=seed,
        chunk_paths=chunk_paths,
    )


def sample_packed_path_totals(fitted, features, offsets, *, seed):
    """Draw one joint realization for every ragged patient path.

    ``offsets[p]:offsets[p + 1]`` identifies all patients in path ``p``.
    One correlated pair of day effects is shared by every patient in that path.
    """

    values = np.asarray(features, dtype=np.float64)
    boundaries = np.asarray(offsets, dtype=np.int64).reshape(-1)
    if (
        values.ndim != 2
        or values.shape[1] != fitted.input_dim
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid packed H-PTO inference matrix")
    if (
        len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] != len(values)
        or (np.diff(boundaries) <= 0).any()
    ):
        raise ValueError("H-PTO path offsets must delimit nonempty contiguous paths")
    components = conditional_components(fitted, values)
    n_paths = len(boundaries) - 1
    row_path = np.repeat(np.arange(n_paths), np.diff(boundaries))
    sigma_p = components["sigma_hurdle"]
    sigma_y = components["sigma_amount"]
    rho = components["correlation"]
    rng = np.random.default_rng(int(seed))
    standard = rng.standard_normal((n_paths, 2))
    hurdle_shock = sigma_p * standard[:, 0]
    amount_shock = sigma_y * (
        rho * standard[:, 0]
        + np.sqrt(max(1.0 - rho**2, 0.0)) * standard[:, 1]
    )
    probability = _expit(
        components["hurdle_logit"] + hurdle_shock[row_path]
    )
    positive = rng.random(len(values)) < probability
    mean = np.exp(
        np.clip(components["log_mean"] + amount_shock[row_path], -30.0, 30.0)
    )
    dispersion = float(components["dispersion"])
    success = dispersion / (dispersion + mean)
    shifted = rng.negative_binomial(dispersion, success)
    patient_demand = (
        positive * (shifted + 1.0) * float(components["demand_unit"])
    )
    return np.bincount(row_path, weights=patient_demand, minlength=n_paths)
