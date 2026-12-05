"""Equal-weight k-nearest-neighbor wSAA."""

from .neighbors import fit_predict_neighbors


def fit_predict_knn(x_train, demand, x_query, *, tau: float, k: int | None = None, n_jobs: int = 1):
    return fit_predict_neighbors(x_train, demand, x_query, tau=tau, k=k, n_jobs=n_jobs)["knn"]


__all__ = ["fit_predict_knn"]
