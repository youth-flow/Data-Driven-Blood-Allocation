import json
import numpy as np
import pandas as pd
import pytest
import torch

import axid_synthetic.generator_mech as generator_mech
from axid_synthetic.generator_mech import MECHDGP, MECHMDCEVFit
from axid_synthetic.mdcev_ech import (
    BoundedMDCEV,
    PackedMDCEVData,
    allocate_bounded_mdcev,
    draw_centered_gumbel,
    effective_parameter_count,
)
from axid_synthetic.mech_calibration import (
    HISTORY_FEATURES,
    PATIENT_FEATURES,
    CountModel,
    InventoryModel,
    LagStateModel,
    MECHCalibration,
    NegativeBinomialRegression,
    PatientFeatureModel,
    calendar_draw,
    visible_summaries,
)
from dat_study.data import DailySets, FoldData
from dat_study.tabular import PsiFeatures


def test_bic_parameter_counts_are_identified_not_factor_coordinates():
    assert [effective_parameter_count(rank) for rank in (0, 1, 2)] == [59, 97, 133]


def test_calendar_is_derived_from_a_generic_day_without_absolute_year():
    calendar, weekday, day_of_year = calendar_draw(np.random.default_rng(3), 1000)
    np.testing.assert_allclose(calendar[:, 0] ** 2 + calendar[:, 1] ** 2, 1.0, atol=1e-12)
    np.testing.assert_allclose(calendar[:, 2] ** 2 + calendar[:, 3] ** 2, 1.0, atol=1e-12)
    np.testing.assert_array_equal(calendar[:, 4], weekday >= 5)
    assert day_of_year.min() >= 0 and day_of_year.max() <= 365


def test_bounded_allocator_resource_cap_kkt_and_empty_set():
    gamma = np.array([0.7, 1.2, 2.0, 0.9])
    phi = np.array([0.2, 1.3, 30.0, 5000.0])
    y, remainder, shadow = allocate_bounded_mdcev(gamma, phi, 55.0, target=280.0, cap=20.0)
    np.testing.assert_allclose(remainder + y.sum(), 55.0, atol=1e-9)
    assert np.all((0 <= y) & (y <= 20))
    marginal = phi / (1 + y / gamma)
    assert np.all(marginal[y <= 1e-8] <= shadow + 1e-7)
    interior = (y > 1e-8) & (y < 20 - 1e-8)
    np.testing.assert_allclose(marginal[interior], shadow, rtol=1e-7)
    assert np.all(marginal[y >= 20 - 1e-8] >= shadow - 1e-7)
    empty, empty_remainder, empty_shadow = allocate_bounded_mdcev([], [], 300.0)
    assert empty.size == 0 and empty_remainder == 300.0 and empty_shadow == 280 / 300


def test_bounded_likelihood_handles_zero_interior_and_cap_with_finite_gradient():
    patient = np.zeros((3, 17))
    day = np.zeros((1, 22))
    y = np.array([0.0, 2.0, 20.0])
    data = PackedMDCEVData.from_arrays(patient, day, y, [50.0], [0, 3])
    model = BoundedMDCEV(rank=2)
    likelihood = model.log_likelihood(data)
    assert torch.isfinite(likelihood)
    shadow = 280.0 / (50.0 - y.sum())
    z = np.log(shadow) + np.log1p(y) + np.euler_gamma
    expected = (
        -np.log(3.0)
        + np.log1p(3.0 / (50.0 - y.sum()))
        - np.exp(-z[0])
        - np.exp(-z[1])
        - z[1]
        + np.log1p(-np.exp(-np.exp(-z[2])))
    )
    np.testing.assert_allclose(float(likelihood.detach()), expected, rtol=1e-12)
    (-likelihood).backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_bounded_likelihood_uses_estimated_nonunit_gumbel_scale():
    patient = np.zeros((3, 17))
    day = np.zeros((1, 22))
    y = np.array([0.0, 2.0, 20.0])
    data = PackedMDCEVData.from_arrays(patient, day, y, [50.0], [0, 3])
    model = BoundedMDCEV(rank=2)
    scale = 1.5
    model.set_gumbel_scale(scale)
    likelihood = model.log_likelihood(data)
    shadow = 280.0 / (50.0 - y.sum())
    z = (np.log(shadow) + np.log1p(y)) / scale + np.euler_gamma
    expected = (
        -np.log(3.0)
        + np.log1p(3.0 / (50.0 - y.sum()))
        - np.exp(-z[0])
        - np.exp(-z[1])
        - z[1]
        - np.log(scale)
        + np.log1p(-np.exp(-np.exp(-z[2])))
    )
    np.testing.assert_allclose(float(likelihood.detach()), expected, rtol=1e-12)
    (-likelihood).backward()
    assert torch.isfinite(model.gumbel_scale_logit.grad)


def test_centered_gumbel_draw_respects_scale_and_mean():
    scale = 0.37
    values = draw_centered_gumbel(np.random.default_rng(31), 200_000, scale=scale)
    assert abs(values.mean()) < 0.004
    np.testing.assert_allclose(values.std(), np.pi * scale / np.sqrt(6), rtol=0.015)
    with pytest.raises(ValueError, match="scale"):
        draw_centered_gumbel(np.random.default_rng(1), 1, scale=0.0)


def test_cap_survival_and_gamma_algebra_remain_stable_at_extreme_predictors():
    data = PackedMDCEVData.from_arrays(np.zeros((1, 17)), np.zeros((1, 22)), [20.0], [50.0], [0, 1])
    for phi_intercept in (-1000.0, 1000.0):
        model = BoundedMDCEV(rank=0)
        with torch.no_grad():
            model.phi_intercept.fill_(phi_intercept)
            model.gamma_intercept.fill_(1000.0)
        likelihood = model.log_likelihood(data)
        assert torch.isfinite(likelihood)
        model.zero_grad(set_to_none=True)
        (-likelihood).backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_lag_model_is_calendar_conditional_positive_definite_and_on_support():
    rng = np.random.default_rng(4)
    n = 180
    weekday = np.arange(n) % 7
    phase = (np.arange(n) % 365) / 365
    daily = pd.DataFrame(
        {
            "dow_sin": np.sin(2 * np.pi * weekday / 7),
            "dow_cos": np.cos(2 * np.pi * weekday / 7),
            "doy_sin": np.sin(2 * np.pi * phase),
            "doy_cos": np.cos(2 * np.pi * phase),
            "is_weekend": (weekday >= 5).astype(float),
        }
    )
    base = rng.gamma(3, 2, size=(n, 8))
    base[:, 6] = rng.poisson(5, n)
    base[:, 7] = np.round(base[:, 7] * 7) / 7
    for j, name in enumerate(HISTORY_FEATURES):
        daily[name] = base[:, j]
    model = LagStateModel.fit(daily)
    assert np.linalg.eigvalsh(model.covariance).min() > 0
    generated = model.sample(rng, daily.iloc[:25][["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend"]])
    assert generated.shape == (25, 8) and np.isfinite(generated).all() and (generated >= 0).all()
    for j, values in enumerate(model.empirical_sorted):
        assert generated[:, j].min() >= values.min() - 1e-9
        assert generated[:, j].max() <= values.max() + 1e-9


def _patient_frame(n=500, seed=7):
    rng = np.random.default_rng(seed)
    purpose = rng.choice(3, n, p=[0.2, 0.6, 0.2])
    request_use = rng.choice([0.0, 1.0, 2.0, 4.0], n, p=[0.35, 0.15, 0.35, 0.15])
    request_reserve = rng.choice([0.0, 2.0, 4.0, 6.0], n, p=[0.25, 0.35, 0.3, 0.1])
    both_zero = (request_use == 0) & (request_reserve == 0)
    request_reserve[both_zero] = 2.0
    diagnosis = rng.choice(4, n)
    surgery = rng.choice(3, n)
    department = rng.choice(3, n)
    hb = np.where(rng.random(n) < 0.3, rng.normal(65, 8, n), rng.normal(130, 15, n)).clip(38, 168)
    hct = (0.3 * hb + rng.normal(0, 2, n)).clip(10.6, 50.2)
    return pd.DataFrame(
        {
            "order_key": [f"o{i}" for i in range(n)],
            "delta": np.zeros(n),
            "request_use": request_use,
            "request_reserve": request_reserve,
            "hb": hb,
            "hct": hct,
            "age": rng.integers(20, 92, n),
            "alt": np.exp(rng.normal(3.0, 0.7, n)).clip(4, 505),
            "diagnosis_bleeding_trauma": diagnosis == 1,
            "diagnosis_hematologic": diagnosis == 2,
            "diagnosis_tumor": diagnosis == 3,
            "prior_transfusion_exposure": rng.integers(0, 2, n),
            "surgery_tumor_organ_resection": surgery == 1,
            "surgery_other": surgery == 2,
            "purpose_surgery_reserve": purpose == 1,
            "purpose_emergency": purpose == 2,
            "department_hematology": department == 1,
            "department_high_acuity": department == 2,
        }
    )


def test_patient_generator_support_exclusivity_and_no_double_zero():
    model = PatientFeatureModel.fit(_patient_frame())
    generated = model.sample(np.random.default_rng(9), 1000, np.zeros(1000))
    assert generated.shape == (1000, 17)
    assert not np.any((generated[:, 1] == 0) & (generated[:, 2] == 0))
    assert np.all((38 <= generated[:, 3]) & (generated[:, 3] <= 168))
    assert np.all((10.6 <= generated[:, 4]) & (generated[:, 4] <= 50.2))
    assert np.all(generated[:, 7:10].sum(axis=1) <= 1)
    assert np.all(generated[:, 11:13].sum(axis=1) <= 1)
    assert np.all(generated[:, 13:15].sum(axis=1) <= 1)
    assert np.all(generated[:, 15:17].sum(axis=1) <= 1)


def _toy_calibration():
    frame = _patient_frame()
    patient_model = PatientFeatureModel.fit(frame)
    patient_values = frame[PATIENT_FEATURES].to_numpy(float)
    lag = LagStateModel(np.zeros((6, 8)), np.eye(8) * 0.05, [np.array([0.0, 1.0, 2.0]) for _ in range(8)])
    coefficient_old = np.zeros(14)
    coefficient_old[0] = np.log(4)
    coefficient_new = np.zeros(14)
    coefficient_new[0] = np.log(2)
    counts = CountModel(
        np.zeros(8),
        np.ones(8),
        NegativeBinomialRegression(coefficient_old, 12.0),
        NegativeBinomialRegression(coefficient_new, 12.0),
        np.array([0.4, 0.35, 0.25]),
        15,
        10,
    )
    return MECHCalibration(
        lag,
        counts,
        patient_model,
        InventoryModel(300.0, 15.0, 250.0, 350.0),
        patient_values.mean(0),
        np.where(patient_values.std(0) > 0, patient_values.std(0), 1.0),
        patient_values.mean(0),
        np.where(patient_values.std(0) > 0, patient_values.std(0), 1.0),
        np.zeros(22),
        np.ones(22),
        {
            "name": "MDCEV-Based Empirically Calibrated Hierarchical DGP",
            "short_name": "MECH-DGP",
            "version": 1,
            "train_start": "2013-01-18",
            "train_end": "2019-12-28",
            "patient_dimension": 17,
            "day_dimension": 23,
            "history_dimension": 8,
            "raw_rows_serialized": False,
        },
    )


def test_calibration_roundtrip_and_compact_generation_are_reproducible(tmp_path, monkeypatch):
    calibration = _toy_calibration()
    calibration_path = tmp_path / "calibration.json"
    calibration.save(calibration_path)
    restored = MECHCalibration.load(calibration_path)
    model = BoundedMDCEV(rank=0)
    model.set_gumbel_scale(0.37)
    fit = MECHMDCEVFit(
        0,
        {k: v.detach().numpy() for k, v in model.state_dict().items()},
        [],
        restored.fingerprint(),
        gumbel_scale=0.37,
        gumbel_scale_mode="estimated_mle",
    )
    fit_path = tmp_path / "mdcev_fit.npz"
    fit.save(fit_path)
    fit = MECHMDCEVFit.load(fit_path)
    np.testing.assert_allclose(fit.gumbel_scale, 0.37, rtol=1e-12)
    assert fit.gumbel_scale_mode == "estimated_mle"
    np.testing.assert_allclose(float(fit.build_model().gumbel_scale.detach()), 0.37, rtol=1e-12)

    captured_scales = []

    def capture_gumbel_scale(rng, size, scale=1.0):
        captured_scales.append(float(scale))
        return draw_centered_gumbel(rng, size, scale=scale)

    monkeypatch.setattr(generator_mech, "draw_centered_gumbel", capture_gumbel_scale)
    dgp = MECHDGP(restored, fit)
    mismatched = _toy_calibration()
    mismatched.metadata["train_end"] = "2019-12-27"
    with pytest.raises(ValueError, match="different calibration"):
        MECHDGP(mismatched, fit)
    first = dgp.sample(3, seed=11)
    second = dgp.sample(3, seed=11)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.existing_patients, b.existing_patients)
        np.testing.assert_array_equal(a.allocations, b.allocations)
        assert abs(a.remainder + a.demand - a.inventory) < 1e-8
        assert np.all((a.allocations >= 0) & (a.allocations <= 20))
        np.testing.assert_allclose(a.summary, visible_summaries(a.existing_patients))
        assert a.all_patients.shape[1] == 17 and a.day_operational.shape == (22,)
    conditional = dgp.simulate_conditional_demand(
        first[0].existing_patients,
        first[0].day_operational,
        first[0].inventory,
        draws=24,
        seed=17,
        chunk_paths=7,
    )
    repeated = dgp.simulate_conditional_demand(
        first[0].existing_patients,
        first[0].day_operational,
        first[0].inventory,
        draws=24,
        seed=17,
        chunk_paths=7,
    )
    np.testing.assert_array_equal(conditional, repeated)
    assert np.all((conditional >= 0) & (conditional <= first[0].inventory))
    output = dgp.generate_compact(tmp_path / "synthetic", n_train=4, n_test=2, train_seed=1, test_seed=2)
    data = FoldData(output)
    assert data.metadata()["order_num_dim"] == 17
    assert data.metadata()["day_feature_dim"] == 23
    assert len(DailySets(data, "train")) == 4 and len(DailySets(data, "eval")) == 2
    assert PsiFeatures().fit(data).transform(data, data.daily_split("train")).shape == (4, 23)
    assert not list(output.glob("*.raw"))
    manifest = json.loads((output / "generation.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "MDCEV-Based Empirically Calibrated Hierarchical DGP"
    np.testing.assert_allclose(manifest["gumbel_scale"], 0.37, rtol=1e-12)
    assert manifest["gumbel_scale_mode"] == "estimated_mle"
    assert captured_scales and set(np.round(captured_scales, 12)) == {0.37}
    schema = json.loads((output / "data_feature_schema.json").read_text(encoding="utf-8"))
    assert schema["demand_grid_step"] is None


def test_fixed_unit_legacy_mdcev_fit_without_scale_coordinate_still_loads(tmp_path):
    calibration = _toy_calibration()
    model = BoundedMDCEV(rank=0)
    state = {k: v.detach().numpy() for k, v in model.state_dict().items() if k != "gumbel_scale_logit"}
    legacy = MECHMDCEVFit(0, state, [], calibration.fingerprint())
    path = tmp_path / "legacy_fit.npz"
    legacy.save(path)
    restored = MECHMDCEVFit.load(path)
    assert restored.gumbel_scale == 1.0
    assert restored.gumbel_scale_mode == "fixed_unit"
    np.testing.assert_allclose(float(restored.build_model().gumbel_scale.detach()), 1.0, rtol=1e-12)
