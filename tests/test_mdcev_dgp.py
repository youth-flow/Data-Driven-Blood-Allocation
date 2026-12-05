from __future__ import annotations

import numpy as np

from dat_study.dgp.mdcev import (
    generate_split,
    load_split,
    sample_controlled_mdcev,
    save_split,
    solve_mdcev_batch,
)


def test_mdcev_solver_respects_resource_and_caps():
    gamma = np.array([[1.0, 2.0], [0.5, 1.5]])
    phi = np.array([[2.0, 0.75], [3.0, 1.25]])
    cap = np.array([[2.0, 1.0], [1.0, 3.0]])
    inventory = np.array([5.0, 4.0])
    allocation, remainder, shadow = solve_mdcev_batch(gamma, phi, cap, inventory)
    np.testing.assert_allclose(remainder + allocation.sum(axis=1), inventory, atol=1e-9)
    assert np.all(allocation >= 0.0)
    assert np.all(allocation <= cap)
    np.testing.assert_allclose(shadow, 1.0 / remainder)


def test_mdcev_generation_is_seed_reproducible():
    first = sample_controlled_mdcev(24, seed=71, chunk_days=7, bisection_iterations=40)
    second = sample_controlled_mdcev(24, seed=71, chunk_days=7, bisection_iterations=40)
    np.testing.assert_array_equal(first.visible_tokens, second.visible_tokens)
    np.testing.assert_array_equal(first.visible_allocations, second.visible_allocations)
    np.testing.assert_array_equal(first.demand, second.demand)


def test_synthetic_split_round_trip(tmp_path):
    arrays = generate_split(19, 17, chunk_days=8, bisection_steps=40)
    path = save_split(tmp_path / "test.npz", arrays, {"split": "test"})
    loaded, metadata = load_split(path)
    assert metadata["split"] == "test"
    assert loaded["summary"].shape == (19, 6)
    assert loaded["tokens"].shape == (19, 25, 3)
    np.testing.assert_array_equal(loaded["demand"], arrays["demand"])
