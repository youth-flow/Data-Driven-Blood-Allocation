"""Deterministic QMC convolution for the real Flat-PTO baseline."""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
import torch


def flat_convolution_quantile(
    probabilities: np.ndarray,
    amounts: np.ndarray,
    new_location: np.ndarray,
    new_scale: np.ndarray,
    *,
    tau: float,
    draws: int,
    seed: int,
    batch_size: int,
    device: str | torch.device,
):
    p = np.asarray(probabilities, dtype=np.float32)
    amount = np.asarray(amounts, dtype=np.float32)
    location = np.asarray(new_location, dtype=np.float32).reshape(-1)
    scale = np.asarray(new_scale, dtype=np.float32).reshape(-1)
    if p.ndim != 2 or amount.shape != p.shape:
        raise ValueError("Patient probabilities and amounts must be aligned matrices")
    if location.shape != (len(p),) or scale.shape != (len(p),):
        raise ValueError("New-demand parameters must align with days")
    if not all(np.isfinite(value).all() for value in (p, amount, location, scale)):
        raise ValueError("Flat-PTO convolution inputs must be finite")
    if (p < 0).any() or (p > 1).any() or (amount < 0).any() or (scale <= 0).any():
        raise ValueError("Flat-PTO convolution inputs violate their support")
    draws, batch_size = int(draws), int(batch_size)
    if draws <= 0 or draws & (draws - 1) or batch_size <= 0 or not 0 < float(tau) < 1:
        raise ValueError("Flat-PTO QMC settings are invalid")
    target = torch.device(device)
    engine = torch.quasirandom.SobolEngine(p.shape[1] + 1, scramble=True, seed=int(seed))
    uniforms = engine.draw(draws, dtype=torch.float32).to(target)
    eps = torch.finfo(uniforms.dtype).eps
    normal_u = uniforms[:, -1].clamp(eps, 1.0 - eps)
    normal = math.sqrt(2.0) * torch.erfinv(2.0 * normal_u - 1.0)
    bernoulli = uniforms[:, :-1]
    kth = int(math.ceil(float(tau) * draws))
    output = np.empty(len(p), dtype=np.float32)
    started = perf_counter()
    with torch.inference_mode():
        for left in range(0, len(p), batch_size):
            right = min(left + batch_size, len(p))
            probability = torch.as_tensor(p[left:right], device=target)
            positive = torch.as_tensor(amount[left:right], device=target)
            visible = (bernoulli.unsqueeze(0) < probability.unsqueeze(1)).to(positive.dtype)
            samples = (visible * positive.unsqueeze(1)).sum(dim=-1)
            samples.add_(torch.as_tensor(location[left:right], device=target).unsqueeze(1))
            samples.add_(
                torch.as_tensor(scale[left:right], device=target).unsqueeze(1) * normal.unsqueeze(0)
            )
            output[left:right] = samples.kthvalue(kth, dim=1).values.cpu().numpy()
    return output, {
        "method": "scrambled_sobol_qmc",
        "draws": draws,
        "seed": int(seed),
        "batch_size": batch_size,
        "patients": int(p.shape[1]),
        "seconds": float(perf_counter() - started),
        "quantile_convention": "higher",
    }


__all__ = ["flat_convolution_quantile"]
