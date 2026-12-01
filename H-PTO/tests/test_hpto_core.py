from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "H-PTO" / "src"))

from hpto import (  # noqa: E402
    HPTOMLEFit,
    HPTOPackedData,
    HierarchicalHurdleNB,
    fit_hpto,
    marginal_log_likelihood,
    sample_packed_path_totals,
    simulate_total_demand,
)


def _tiny_data():
    rng = np.random.default_rng(4)
    days, patients, width = 6, 5, 3
    features = rng.normal(size=(days * patients, width))
    day_index = np.repeat(np.arange(days), patients)
    demand = np.zeros(days * patients)
    demand[[1, 5, 9, 12, 18, 24, 27]] = [1.5, 2.0, 0.5, 3.0, 2.0, 1.0, 4.0]
    return HPTOPackedData.from_outcomes(
        features,
        day_index,
        demand,
        feature_names=("a", "x", "s"),
        feature_center=np.zeros(width),
        feature_scale=np.ones(width),
        provenance={"training_period": "toy"},
    )


def _tensors(data):
    return (
        torch.as_tensor(data.features, dtype=torch.float64),
        torch.as_tensor(data.day_index, dtype=torch.long),
        torch.as_tensor(data.positive, dtype=torch.bool),
        torch.as_tensor(data.shifted_counts, dtype=torch.float64),
        data.n_days,
    )


def test_marginal_likelihood_is_finite_and_differentiable():
    data = _tiny_data()
    model = HierarchicalHurdleNB(data.input_dim)
    value = marginal_log_likelihood(model, _tensors(data), nodes=3)
    assert torch.isfinite(value)
    (-value).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_fit_save_load_and_simulate(tmp_path):
    data = _tiny_data()
    fitted = fit_hpto(
        data,
        nodes=3,
        validation_nodes=5,
        fixed_steps=3,
        adam_steps=2,
        lbfgs_steps=2,
        gradient_tolerance=1e9,
        quadrature_tolerance_per_day=1e9,
        device="cpu",
    )
    assert fitted.input_dim == 3
    assert np.isfinite(fitted.diagnostics["log_likelihood"])
    path = tmp_path / "hpto.npz"
    fitted.save(path)
    loaded = HPTOMLEFit.load(path)
    np.testing.assert_allclose(loaded.feature_center, data.feature_center)
    np.testing.assert_allclose(loaded.standardize_features(data.features), data.features)
    assert loaded.provenance == {"training_period": "toy"}
    draws = simulate_total_demand(loaded, data.features[:5], draws=32, seed=8, chunk_paths=7)
    assert draws.shape == (32,)
    assert np.isfinite(draws).all() and (draws >= 0).all()
    packed = sample_packed_path_totals(
        loaded,
        data.features[:7],
        [0, 2, 7],
        seed=9,
    )
    assert packed.shape == (2,)
    assert np.isfinite(packed).all() and (packed >= 0).all()


def test_patient_amount_grid_is_enforced():
    with np.testing.assert_raises_regex(ValueError, "unit grid"):
        HPTOPackedData.from_outcomes(np.ones((2, 1)), [0, 0], [0.0, 0.7])
