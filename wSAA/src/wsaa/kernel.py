"""Adaptive tricubic-kernel wSAA."""

from .neighbors import adaptive_tricubic_weights, fit_predict_neighbors


def fit_predict_kernel(x_train, demand, x_query, *, tau: float, k: int | None = None, n_jobs: int = 1):
    return fit_predict_neighbors(x_train, demand, x_query, tau=tau, k=k, n_jobs=n_jobs)["kernel"]


__all__ = ["adaptive_tricubic_weights", "fit_predict_kernel"]
