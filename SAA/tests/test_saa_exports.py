import numpy as np

from saa import predict_saa


def test_saa_public_estimator():
    np.testing.assert_array_equal(predict_saa([1.0, 2.0, 3.0], 2, tau=0.5), [2.0, 2.0])
