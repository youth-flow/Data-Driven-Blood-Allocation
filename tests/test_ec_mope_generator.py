from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import nbinom

from axid_synthetic.mech_calibration import (
    PATIENT_FEATURES,
    visible_summaries,
)
from dat_study.ec_mope_generator import (
    ECMoPEFeatureCalibration,
    HierarchicalEmpiricalMarginal,
    _validate_weights_provenance,
    component_weights,
    mixture_quantile,
    sample_predictive_mixture,
    select_component_indices,
)


def test_weights_provenance_must_match_loaded_experts():
    artifacts = {
        "L-PTO": {"20261130": "linear-sha"},
        "NN-PTO": {"20261130": "nn-sha"},
        "Set-PTO": {"20261130": "set-sha"},
    }
    ensemble = SimpleNamespace(manifest_sha256="manifest-sha", artifacts=artifacts)
    payload = {
        "provenance": {
            "source_manifest_sha256": "manifest-sha",
            "families": {
                "L-PTO": {"seeds": [20261130], "artifacts": dict(artifacts["L-PTO"])},
                "NN-PTO": {
                    "seeds": [20261130],
                    "artifacts": dict(artifacts["NN-PTO"]),
                    "within_family_aggregation": "equal_probability_mixture",
                },
                "Set-PTO": {
                    "seeds": [20261130],
                    "artifacts": dict(artifacts["Set-PTO"]),
                    "within_family_aggregation": "equal_probability_mixture",
                },
            },
        }
    }
    _validate_weights_provenance(payload, ensemble)

    payload["provenance"]["source_manifest_sha256"] = "other-manifest"
    with pytest.raises(ValueError, match="different expert manifest"):
        _validate_weights_provenance(payload, ensemble)
    payload["provenance"]["source_manifest_sha256"] = "manifest-sha"
    payload["provenance"]["families"]["NN-PTO"]["artifacts"]["20261130"] = "other-nn"
    with pytest.raises(ValueError, match="different NN-PTO artifacts"):
        _validate_weights_provenance(payload, ensemble)


def test_component_weights_expand_family_probability_mixture():
    expanded = component_weights([0.4, 0.1, 0.5])
    np.testing.assert_allclose(expanded, [0.4, *([0.02] * 5), *([0.1] * 5)])
    assert expanded.sum() == 1.0


def test_common_uniform_component_selection_changes_only_weights():
    family_u = np.array([0.1, 0.35, 0.7, 0.99])
    seed_u = np.array([0.0, 0.21, 0.59, 0.999])
    mle_family, mle_component = select_component_indices([0.4, 0.0, 0.6], family_u, seed_u)
    ew_family, ew_component = select_component_indices([1 / 3, 1 / 3, 1 / 3], family_u, seed_u)
    np.testing.assert_array_equal(mle_family, [0, 0, 2, 2])
    np.testing.assert_array_equal(mle_component, [0, 0, 8, 10])
    np.testing.assert_array_equal(ew_family, [0, 1, 2, 2])
    np.testing.assert_array_equal(ew_component, [0, 2, 8, 10])


def test_predictive_sampling_uses_selected_nb2_inverse_cdf():
    means = np.tile(np.arange(1, 12, dtype=float), (3, 1))
    dispersions = np.full_like(means, 4.0)
    family_u = np.array([0.1, 0.2, 0.3])
    seed_u = np.array([0.1, 0.2, 0.3])
    count_u = np.array([0.25, 0.5, 0.75])
    demand, family, component = sample_predictive_mixture(
        means, dispersions, [1.0, 0.0, 0.0], family_u, seed_u, count_u
    )
    expected = nbinom.ppf(count_u, 4.0, 4.0 / 5.0) * 0.5
    np.testing.assert_allclose(demand, expected)
    np.testing.assert_array_equal(family, 0)
    np.testing.assert_array_equal(component, 0)


def test_exact_mixture_quantile_matches_one_component_nb2():
    means = np.tile(np.arange(1, 12, dtype=float), (2, 1))
    dispersions = np.full_like(means, 7.0)
    expected = nbinom.ppf(0.9, 7.0, 7.0 / 8.0) * 0.5
    np.testing.assert_allclose(mixture_quantile(means, dispersions, [1.0, 0.0, 0.0]), expected)


def test_hierarchical_calibration_serializes_no_patient_rows():
    fitted = ECMoPEFeatureCalibration(
        fit_start="2013-01-18",
        fit_end="2018-12-28",
        neighbor_k=3,
        training_days=2171,
        visible_patients=118610,
        processed_manifest_sha256="manifest",
        preprocessing_state_sha256="scaler",
        data_identity="identity",
    )
    payload = fitted.to_dict()
    assert payload["protocol_version"] == "ec_mope_h_feature_calibration_v1"
    assert payload["marginal"] == "hierarchical_empirical_recombination"
    assert payload["raw_rows_serialized"] is False
    assert "patients" not in payload and "daily" not in payload
    assert ECMoPEFeatureCalibration.from_dict(payload) == fitted


def test_hierarchical_empirical_sampler_preserves_complete_tokens_and_recomputes_summaries():
    patients = np.zeros((7, len(PATIENT_FEATURES)), dtype=float)
    patients[:, 0] = [1, 2, 2, 1, 3, 1, 3]
    patients[:, 1] = np.arange(1, 8)
    patients[:, 2] = np.arange(11, 18)
    patients[:, 3] = np.arange(91, 98)
    patients[:, 4] = np.arange(31, 38)
    patients[:, 5:] = np.arange(7)[:, None]
    marginal = HierarchicalEmpiricalMarginal(
        calendar=np.arange(15, dtype=float).reshape(3, 5),
        history=np.arange(24, dtype=float).reshape(3, 8),
        inventory=np.array([200.0, 250.0, 300.0]),
        patients=patients,
        delta_counts=np.array([[1, 2, 0], [1, 0, 1], [1, 0, 1]], dtype=np.int32),
        day_delta_indices=(
            (np.array([0]), np.array([1, 2]), np.array([], dtype=int)),
            (np.array([3]), np.array([], dtype=int), np.array([4])),
            (np.array([5]), np.array([], dtype=int), np.array([6])),
        ),
        neighbors=np.array([[0, 1], [1, 0], [2, 1]], dtype=np.int32),
    )
    first = marginal.sample(np.random.default_rng(42), 64)
    second = marginal.sample(np.random.default_rng(42), 64)
    for left, right in zip(first, second):
        np.testing.assert_allclose(left, right)
    generated, offsets, operational, inventory = first
    assert generated.shape[1] == len(PATIENT_FEATURES)
    assert set(np.rint(generated[:, 0]).astype(int)) <= {1, 2, 3}
    original_rows = {tuple(row) for row in patients}
    assert all(tuple(row) in original_rows for row in generated)
    actual_count_tuples = {tuple(row) for row in marginal.delta_counts}
    donor_blocks = [
        sorted(tuple(row) for row in patients[[*day[0], *day[1], *day[2]]])
        for day in marginal.day_delta_indices
    ]
    for day in range(64):
        token = generated[offsets[day] : offsets[day + 1]]
        count_tuple = tuple(int(np.sum(token[:, 0] == delta)) for delta in (1, 2, 3))
        assert count_tuple in actual_count_tuples
        assert sorted(tuple(row) for row in token) in donor_blocks
        np.testing.assert_allclose(operational[day, 5:14], visible_summaries(token))
    assert all(tuple(row) in {tuple(x) for x in marginal.calendar} for row in operational[:, :5])
    assert set(inventory) <= set(marginal.inventory)
