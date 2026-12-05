import numpy as np
import torch

from e2e import build_e2e_nn, build_e2e_set, fit_linear_e2e, pinball_loss


def test_linear_nn_and_set_contracts():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(32, 6))
    y = np.maximum(0.0, 3.0 + x[:, 0] - x[:, 1])
    assert fit_linear_e2e(x, y, tau=0.9).predict(x[:3]).shape == (3,)

    nn_model = build_e2e_nn(6, initial_quantile=4.0)
    prediction = nn_model(torch.as_tensor(x[:3], dtype=torch.float32))
    assert prediction.shape == (3,)
    assert torch.isfinite(pinball_loss(prediction, torch.ones(3), 0.9))

    set_model = build_e2e_set(3, 3, initial_quantile=4.0).eval()
    day = torch.randn(4, 3)
    patients = torch.randn(4, 5, 3)
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 4, dtype=torch.bool)
    permutation = torch.tensor([2, 0, 1, 4, 3])
    with torch.inference_mode():
        first = set_model(day, patients, mask)
        second = set_model(day, patients[:, permutation], mask[:, permutation])
    torch.testing.assert_close(first, second)
