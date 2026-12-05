from __future__ import annotations

import numpy as np

from ec_mope_dgp import (
    ECMoPEDGP,
    FeatureBatch,
    FrozenLocationScaleExpert,
    HierarchicalEmpiricalMarginal,
    fit_constant_softmax_gate,
    fit_gate_from_training_data,
)


def _features(days=12):
    rng = np.random.default_rng(3)
    day = rng.normal(size=(days, 4)).astype(np.float32)
    summaries = rng.normal(size=(days, 2)).astype(np.float32)
    patients = rng.normal(size=(days, 5, 3)).astype(np.float32)
    mask = np.arange(5)[None, :] < (1 + np.arange(days)[:, None] % 5)
    patients[~mask] = 0.0
    return FeatureBatch(day, summaries, np.c_[day, summaries], patients, mask)


def _experts():
    result = []
    for index, name in enumerate(("L-PTO", "NN-PTO", "Set-PTO")):
        offset = float(index)

        def parameters(features, value=offset):
            return np.full(len(features.day), 4.0 + value), np.full(len(features.day), 0.8)

        result.append(FrozenLocationScaleExpert(name, f"frozen-{index}", "normal", parameters))
    return result


def test_constant_gate_is_identified_and_prefers_the_better_expert():
    values = np.column_stack((np.zeros(200), np.full(200, -2.0), np.full(200, -4.0)))
    fit = fit_constant_softmax_gate(values)
    assert fit.free_parameters == 2
    assert fit.weights[0] > 0.99
    assert fit.to_dict()["reference_expert"] == "Set-PTO"


def test_hierarchical_marginal_is_reproducible_and_copies_complete_blocks():
    training = _features()
    marginal = HierarchicalEmpiricalMarginal(training, data_identity="fixture", neighbor_k=3)
    first = marginal.sample(40, np.random.default_rng(9))
    second = marginal.sample(40, np.random.default_rng(9))
    np.testing.assert_array_equal(first.aggregate, second.aggregate)
    np.testing.assert_array_equal(first.patients, second.patients)
    observed_blocks = {value.tobytes() for value in training.patients}
    assert all(value.tobytes() in observed_blocks for value in first.patients)
    assert marginal.calibration.to_dict()["raw_rows_serialized"] is False


def test_frozen_experts_gate_fit_and_generation_are_composable():
    training = _features(30)
    experts = _experts()
    demand = np.full(30, 4.1)
    gate = fit_gate_from_training_data(experts, training, demand)
    marginal = HierarchicalEmpiricalMarginal(training, data_identity="fixture", neighbor_k=3)
    generated = ECMoPEDGP(marginal, experts, gate).sample(64, seed=11)
    assert generated.demand.shape == (64,)
    assert generated.features.patients.shape == (64, 5, 3)
    assert set(np.unique(generated.expert_index)) <= {0, 1, 2}
    assert np.isfinite(generated.demand).all() and (generated.demand >= 0).all()
