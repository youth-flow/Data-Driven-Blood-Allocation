import numpy as np
import torch
from scipy.stats import norm

from pto import (
    FlatPTO,
    build_pto_nn,
    distribution_nll,
    distribution_quantile,
    fit_linear_pto,
    flat_convolution_quantile,
)


def test_normal_and_lognormal_share_the_architecture_contract():
    location = torch.tensor([1.0, 2.0])
    sigma = torch.tensor(0.5)
    z = norm.ppf(0.9)
    torch.testing.assert_close(distribution_quantile(location, sigma, 0.9, "normal"), location + sigma * z)
    torch.testing.assert_close(
        distribution_quantile(location, sigma, 0.9, "lognormal"), torch.expm1(location + sigma * z)
    )
    target = torch.tensor([1.0, 3.0])
    assert torch.isfinite(distribution_nll(location, sigma, target, "normal"))
    assert torch.isfinite(distribution_nll(location, sigma, target, "lognormal"))

    rng = np.random.default_rng(11)
    x = rng.normal(size=(80, 4))
    y = np.maximum(0.0, 5.0 + 2.0 * x[:, 0] + rng.normal(scale=0.5, size=80))
    for family in ("normal", "lognormal"):
        assert np.isfinite(fit_linear_pto(x, y, family=family).quantile(x[:6], 0.9)).all()
        model = build_pto_nn(4, family, 1e-4)
        value = model(torch.as_tensor(x[:6], dtype=torch.float32))
        assert torch.isfinite(model.quantile(value, 0.9)).all()


def test_flat_uses_day_and_own_patient_without_cross_patient_pooling():
    torch.manual_seed(9)
    model = FlatPTO(3, 3, 1e-4, amount_cap_index=0)
    day = torch.zeros(2, 3)
    patients = torch.rand(2, 4, 3) * 4.0
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.patient_encoder[0].weight[:, :3].fill_(0.1)
        model.patient_encoder[0].bias.fill_(1.0)
        model.patient_encoder[2].weight.fill_(0.1)
        model.patient_encoder[2].bias.fill_(1.0)
        model.positive_head.weight.fill_(0.1)
        model.amount_head.weight.fill_(0.1)
        first = model(day, patients, mask)
        shifted = model(torch.ones_like(day), patients, mask)
        changed = patients.clone()
        changed[0, 2] += 100.0
        changed_other = model(day, changed, mask)
    assert not torch.equal(first[0][mask], shifted[0][mask])
    torch.testing.assert_close(first[0][0, 0], changed_other[0][0, 0])
    assert torch.all(model.positive_amount(first[1])[mask] <= patients[..., 0][mask] + 1e-6)


def test_flat_sobol_convolution_is_reproducible():
    probability = np.array([[0.25, 0.75], [0.5, 0.5]], dtype=np.float32)
    amount = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
    location = np.array([2.0, 5.0], dtype=np.float32)
    scale = np.array([0.5, 1.0], dtype=np.float32)
    first, diagnostic = flat_convolution_quantile(
        probability, amount, location, scale, draws=1024, seed=19, batch_size=2, device="cpu"
    )
    second, _ = flat_convolution_quantile(
        probability, amount, location, scale, draws=1024, seed=19, batch_size=1, device="cpu"
    )
    np.testing.assert_array_equal(first, second)
    assert diagnostic["method"] == "scrambled_sobol_qmc"
    assert diagnostic["quantile_convention"] == "higher"
