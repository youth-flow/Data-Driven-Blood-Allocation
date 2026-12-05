import numpy as np

from wsaa import ForestSpecification, fit_predict_kernel, fit_predict_knn


def test_wsaa_variants_are_public():
    x = np.arange(4.0)[:, None]
    y = np.arange(4.0)
    assert fit_predict_knn(x, y, x[:2], tau=0.5, k=3).shape == (2,)
    assert fit_predict_kernel(x, y, x[:2], tau=0.5, k=3).shape == (2,)
    assert ForestSpecification().n_estimators == 500
