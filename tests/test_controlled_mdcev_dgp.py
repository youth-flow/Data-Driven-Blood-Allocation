import json

import numpy as np
import pytest

from axid_synthetic.mdcev_ech import allocate_bounded_mdcev
from dat_study.controlled_mdcev_dgp import (
    MAX_TOTAL_PATIENTS,
    MAX_VISIBLE_PATIENTS,
    PROTOCOL_VERSION,
    ControlledMDCEVSample,
    generate_split,
    load_split,
    sample_controlled_mdcev,
    save_split,
    solve_mdcev_batch,
)


def test_vectorized_log_outside_solver_matches_scalar_reference_and_kkt():
    gamma = np.array(
        [
            [0.7, 1.2, 2.0, 0.9],
            [1.1, 0.8, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    phi = np.array(
        [
            [0.2, 1.3, 30.0, 5000.0],
            [0.5, 2.0, 1.4, 0.8],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    cap = np.array(
        [
            [0.5, 1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    mask = np.array(
        [
            [True, True, True, True],
            [True, True, False, False],
            [False, False, False, False],
        ]
    )
    inventory = np.array([7.5, 3.0, 4.0])

    allocation, remainder, shadow = solve_mdcev_batch(gamma, phi, cap, inventory, mask)

    for row in range(len(inventory)):
        selected = mask[row]
        expected_y, expected_r, expected_lambda = allocate_bounded_mdcev(
            gamma[row, selected],
            phi[row, selected],
            inventory[row],
            target=1.0,
            cap=cap[row, selected],
        )
        np.testing.assert_allclose(allocation[row, selected], expected_y, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(remainder[row], expected_r, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(shadow[row], expected_lambda, rtol=1e-11, atol=1e-11)
        assert np.all(allocation[row, ~selected] == 0.0)

    np.testing.assert_allclose(remainder + allocation.sum(axis=1), inventory, rtol=0.0, atol=1e-10)
    marginal = phi / (1.0 + allocation / gamma)
    interior = mask & (allocation > 1e-8) & (allocation < cap - 1e-8)
    np.testing.assert_allclose(marginal[interior], np.broadcast_to(shadow[:, None], gamma.shape)[interior], rtol=1e-8)


def test_generation_is_chunk_invariant_and_obeys_information_contract():
    first = sample_controlled_mdcev(137, seed=2026120201, chunk_days=11)
    second = sample_controlled_mdcev(137, seed=2026120201, chunk_days=53)

    for name in (
        "visible_tokens",
        "visible_mask",
        "visible_allocations",
        "summary",
        "inventory",
        "demand",
        "clinical_pressure",
        "n_minus",
        "n_plus",
        "remainder",
        "shadow_price",
        "demand_minus",
        "demand_plus",
    ):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))

    assert first.visible_tokens.shape == (137, MAX_VISIBLE_PATIENTS, 3)
    assert first.visible_mask.shape == (137, MAX_VISIBLE_PATIENTS)
    assert first.visible_allocations.shape == (137, MAX_VISIBLE_PATIENTS)
    assert first.summary.shape == (137, 6)
    np.testing.assert_array_equal(first.visible_mask.sum(axis=1), first.n_minus)
    assert np.all(first.visible_tokens[~first.visible_mask] == 0.0)
    assert np.all(first.visible_allocations[~first.visible_mask] == 0.0)
    assert np.all((first.visible_tokens >= 0.0) & (first.visible_tokens <= 1.0))
    assert np.all((first.summary >= 0.0) & (first.summary <= 1.0))
    assert np.all(first.n_minus + first.n_plus <= MAX_TOTAL_PATIENTS)
    assert np.all((first.demand >= 0.0) & (first.demand < first.inventory))
    np.testing.assert_allclose(first.demand + first.remainder, first.inventory, rtol=0.0, atol=2e-10)
    np.testing.assert_allclose(first.demand_minus + first.demand_plus, first.demand, rtol=0.0, atol=2e-10)

    raw = first.raw_visible_tokens()
    assert np.all(first.visible_allocations[first.visible_mask] <= raw[..., 0][first.visible_mask])
    np.testing.assert_allclose(
        first.visible_allocations.sum(axis=1), first.demand_minus, rtol=0.0, atol=2e-9
    )
    np.testing.assert_allclose(first.summary[:, 3], raw[..., 0].sum(axis=1) / 150.0, atol=2e-7)
    np.testing.assert_allclose(first.summary[:, 4], raw[..., 1].sum(axis=1) / 25.0, atol=2e-7)
    np.testing.assert_allclose(first.summary[:, 5], raw[..., 2].sum(axis=1) / 25.0, atol=2e-7)


def test_frozen_marginals_and_prior_predictive_are_non_degenerate():
    sample = sample_controlled_mdcev(20_000, seed=2026120203, chunk_days=1000)
    raw = sample.raw_visible_tokens()
    visible_u = raw[..., 0][sample.visible_mask]
    visible_r = raw[..., 1][sample.visible_mask]
    visible_s = raw[..., 2][sample.visible_mask]

    assert abs(sample.clinical_pressure.mean() - 0.5) < 0.008
    assert abs(sample.inventory.mean() - 40.0) < 0.25
    assert abs(sample.n_minus.mean() - 15.0) < 0.08
    assert abs(sample.n_plus.mean() - 4.5) < 0.07
    assert np.corrcoef(sample.n_minus, sample.n_plus)[0, 1] > 0.30
    assert abs(visible_u.mean() - 2.35) < 0.015
    assert abs(visible_r.mean() - 0.4) < 0.003
    assert abs(visible_s.mean() - 0.4) < 0.003

    audit = sample.audit()
    assert audit["protocol_version"] == PROTOCOL_VERSION
    assert 16.2 < audit["demand_mean"] < 17.8
    assert 0.38 < audit["demand_fraction_mean"] < 0.46
    assert 0.0 <= audit["zero_demand_rate"] < 0.01
    assert audit["demand_fraction_max"] < 1.0
    assert audit["resource_residual_max"] < 2e-9


def test_sample_and_runner_npz_round_trip_without_hidden_patient_tokens(tmp_path):
    sample = sample_controlled_mdcev(41, seed=77, chunk_days=13)
    sample_path = sample.save(tmp_path / "sample.npz")
    restored = ControlledMDCEVSample.load(sample_path)
    np.testing.assert_array_equal(restored.visible_tokens, sample.visible_tokens)
    np.testing.assert_array_equal(restored.visible_allocations, sample.visible_allocations)
    np.testing.assert_array_equal(restored.summary, sample.summary)
    np.testing.assert_array_equal(restored.demand, sample.demand)

    with np.load(sample_path, allow_pickle=False) as archive:
        assert "tokens" in archive and "mask" in archive
        assert "visible_allocations" in archive
        assert "all_tokens" not in archive and "new_tokens" not in archive
        metadata = json.loads(str(archive["metadata_json"]))
        assert metadata["protocol_version"] == PROTOCOL_VERSION

    arrays = generate_split(31, 123, chunk_days=7, bisection_steps=70)
    required = {
        "summary",
        "tokens",
        "mask",
        "visible_allocations",
        "inventory",
        "demand",
        "n_minus",
        "n_plus",
    }
    assert required <= set(arrays)
    output = save_split(tmp_path / "runner.npz", arrays, {"split": "train", "seed": 123})
    loaded, metadata = load_split(output)
    assert metadata["protocol_version"] == PROTOCOL_VERSION
    assert metadata["split"] == "train" and metadata["seed"] == 123
    for name, values in arrays.items():
        np.testing.assert_array_equal(loaded[name], values)

    with pytest.raises(FileExistsError):
        save_split(output, arrays, {})

    one_day = sample_controlled_mdcev(1, seed=5, chunk_days=1)
    assert one_day.audit()["N_minus_N_plus_correlation"] is None
    ControlledMDCEVSample.load(one_day.save(tmp_path / "one-day.npz"))

