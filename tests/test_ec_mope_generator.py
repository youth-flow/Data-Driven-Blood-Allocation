from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom

from axid_synthetic.mech_calibration import CALENDAR_FEATURES, HISTORY_FEATURES
from dat_study.ec_mope_generator import (
    ContextCopula,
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


def test_context_copula_is_reproducible_and_restores_measurement_grids(tmp_path):
    rows = 80
    day = np.arange(rows)
    frame = pd.DataFrame(
        {
            "decision_day": pd.date_range("2013-01-01", periods=rows),
            "split": "train",
            "supervised_eligible": True,
            **{
                name: np.sin(day / (index + 3)) if index < 4 else (day % 7 >= 5).astype(float)
                for index, name in enumerate(CALENDAR_FEATURES)
            },
            "past_D_lag1": (day % 40) / 2,
            "past_D_roll7_mean": (day % 70) / 7,
            "past_D_roll7_std": 1 + (day % 11) / 3,
            "past_D_lag7": ((day + 3) % 40) / 2,
            "past_D_new_lag1": (day % 28) / 2,
            "past_D_new_roll7_mean": (day % 42) / 7,
            "past_new_applications_count_lag1": day % 31,
            "past_new_applications_count_roll7_mean": (day % 63) / 7,
            "It": 200 + (day % 50) / 2,
        }
    )
    frame.to_csv(tmp_path / "daily_features.csv", index=False)
    fitted = ContextCopula.fit(tmp_path, "2013-03-21")
    calendar = frame[CALENDAR_FEATURES].to_numpy(float)[:16]
    first = fitted.sample(np.random.default_rng(42), calendar)
    second = fitted.sample(np.random.default_rng(42), calendar)
    np.testing.assert_allclose(first[0], second[0])
    np.testing.assert_allclose(first[1], second[1])
    history, inventory = first
    assert history.shape == (16, len(HISTORY_FEATURES))
    np.testing.assert_allclose(history[:, [0, 3, 4]] * 2, np.rint(history[:, [0, 3, 4]] * 2))
    np.testing.assert_allclose(history[:, [1, 5]] * 14, np.rint(history[:, [1, 5]] * 14))
    np.testing.assert_allclose(inventory * 2, np.rint(inventory * 2))
