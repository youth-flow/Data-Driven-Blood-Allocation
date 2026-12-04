"""Deterministic quasi-Monte Carlo convolution for the Flat-PTO baseline."""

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
    tau: float = 0.9,
    draws: int = 16_384,
    seed: int = 2026120304,
    batch_size: int = 64,
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Convolve patient two-point laws and the new-demand Normal law.

    Each visible patient contributes ``0`` with probability ``1-p`` and its
    predicted positive amount with probability ``p``.  The final component is
    Normal.  A scrambled Sobol rule supplies fixed, common convolution draws;
    the returned quantile uses the empirical higher-quantile convention.
    """

    p = np.asarray(probabilities, dtype=np.float32)
    m = np.asarray(amounts, dtype=np.float32)
    location = np.asarray(new_location, dtype=np.float32).reshape(-1)
    scale = np.asarray(new_scale, dtype=np.float32).reshape(-1)
    if p.ndim != 2 or m.shape != p.shape:
        raise ValueError("probabilities and amounts must be aligned day-by-patient matrices")
    if location.shape != (len(p),) or scale.shape != (len(p),):
        raise ValueError("new-location and new-scale vectors must align with the days")
    if not all(np.isfinite(value).all() for value in (p, m, location, scale)):
        raise ValueError("Flat-PTO convolution inputs must be finite")
    if (p < 0.0).any() or (p > 1.0).any() or (m < 0.0).any() or (scale <= 0.0).any():
        raise ValueError("Flat-PTO probabilities, amounts, or scales are outside their support")
    tau = float(tau)
    draws, batch_size = int(draws), int(batch_size)
    if not 0.0 < tau < 1.0 or draws <= 0 or batch_size <= 0:
        raise ValueError("tau, draws, and batch_size are invalid")
    if draws & (draws - 1):
        raise ValueError("Sobol convolution draws must be a power of two")

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for Flat-PTO convolution but is unavailable")
    started = perf_counter()
    engine = torch.quasirandom.SobolEngine(
        dimension=p.shape[1] + 1,
        scramble=True,
        seed=int(seed),
    )
    uniforms = engine.draw(draws, dtype=torch.float32).to(target_device)
    eps = torch.finfo(uniforms.dtype).eps
    normal_uniform = uniforms[:, -1].clamp(eps, 1.0 - eps)
    normal_draw = math.sqrt(2.0) * torch.erfinv(2.0 * normal_uniform - 1.0)
    bernoulli_uniform = uniforms[:, :-1]
    kth = int(math.ceil(tau * draws))
    output = np.empty(len(p), dtype=np.float32)

    with torch.inference_mode():
        for left in range(0, len(p), batch_size):
            right = min(left + batch_size, len(p))
            probability = torch.as_tensor(p[left:right], device=target_device)
            amount = torch.as_tensor(m[left:right], device=target_device)
            visible = (
                bernoulli_uniform.unsqueeze(0) < probability.unsqueeze(1)
            ).to(amount.dtype)
            samples = (visible * amount.unsqueeze(1)).sum(dim=-1)
            samples.add_(
                torch.as_tensor(location[left:right], device=target_device).unsqueeze(1)
            )
            samples.add_(
                torch.as_tensor(scale[left:right], device=target_device).unsqueeze(1)
                * normal_draw.unsqueeze(0)
            )
            output[left:right] = samples.kthvalue(kth, dim=1).values.cpu().numpy()

    diagnostics: dict[str, float | int | str] = {
        "method": "scrambled_sobol_qmc",
        "draws": draws,
        "seed": int(seed),
        "batch_size": batch_size,
        "patients": int(p.shape[1]),
        "seconds": float(perf_counter() - started),
        "quantile_convention": "higher",
    }
    return output, diagnostics


__all__ = ["flat_convolution_quantile"]
