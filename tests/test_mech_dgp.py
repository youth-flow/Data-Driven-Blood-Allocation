import json
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
import torch

import axid_synthetic.generator_mech as generator_mech
from axid_synthetic.generator_mech import MECHDGP, MECHMDCEVFit
from axid_synthetic.linear_mdcev import (
    DEFAULT_QUADRATURE_NODES,
    LinearOutsideMDCEV,
    PackedLinearMDCEVData,
    allocate_linear_mdcev,
    packed_linear_mdcev_training_data,
)
from axid_synthetic.mdcev_ech import (
    GAUSS_HERMITE_NODES,
    OPERATIONAL_DAY_DIM,
    BoundedMDCEV,
    PackedMDCEVData,
    RankFit,
    allocate_bounded_mdcev,
    draw_centered_gumbel,
    draw_day_shock,
    effective_parameter_count,
    fit_bounded_mdcev_rank,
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


def _legacy_log_gumbel_survival(z):
    """Pre-aggregation cap contribution retained as a test-only reference."""

    result = torch.empty_like(z)
    near_one = z < -20.0
    result[near_one] = 0.0
    asymptotic = z > 20.0
    result[asymptotic] = -z[asymptotic]
    regular = ~(near_one | asymptotic)
    if bool(regular.any()):
        tail_argument = torch.exp(-z[regular])
        result[regular] = torch.log(-torch.expm1(-tail_argument))
    return result


def _legacy_direct_conditional_daily(model, data, shock_nodes, *, target=280.0, cap=20.0, tolerance=1e-8):
    """Original direct ``nodes x patients`` likelihood for regression tests."""

    shock_nodes = torch.as_tensor(shock_nodes, dtype=data.patient.dtype, device=data.patient.device).reshape(-1)
    counts = data.offsets[1:] - data.offsets[:-1]
    day_index = torch.repeat_interleave(torch.arange(data.n_days, device=data.patient.device), counts)
    daily_demand = data.y.new_zeros(data.n_days).scatter_add(0, day_index, data.y)
    remainder = data.inventory - daily_demand
    shadow_price = float(target) / remainder

    row_day = data.day[day_index]
    log_gamma, v = model.log_parameters(data.patient, row_day)
    log_y = torch.where(data.y > 0, torch.log(data.y), -torch.inf)
    log_gamma_plus_y = torch.logaddexp(log_gamma, log_y)
    e = torch.log(shadow_price[day_index]) + log_gamma_plus_y - log_gamma - v
    scale = model.gumbel_scale
    log_scale = torch.log(scale)
    z = (e.unsqueeze(0) - shock_nodes.unsqueeze(1)) / scale + float(np.euler_gamma)
    at_cap = data.y >= cap - tolerance
    zero = data.y <= tolerance
    interior = ~(zero | at_cap)

    row_contribution = torch.empty_like(z)
    not_cap = ~at_cap
    if bool(not_cap.any()):
        ordinary_z = z[:, not_cap]
        is_interior = interior[not_cap].to(z.dtype).unsqueeze(0)
        row_contribution[:, not_cap] = (
            -torch.exp(-ordinary_z) - is_interior * ordinary_z - is_interior * log_scale
        )
    if bool(at_cap.any()):
        row_contribution[:, at_cap] = _legacy_log_gumbel_survival(z[:, at_cap])
    daily_rows = z.new_zeros((len(shock_nodes), data.n_days))
    daily_rows.scatter_add_(1, day_index.unsqueeze(0).expand(len(shock_nodes), -1), row_contribution)

    jacobians = []
    for day in range(data.n_days):
        terms = log_gamma_plus_y[interior & (day_index == day)]
        if terms.numel():
            jacobians.append(-terms.sum() + torch.nn.functional.softplus(torch.logsumexp(terms, 0) - torch.log(remainder[day])))
        else:
            jacobians.append(log_gamma_plus_y.new_zeros(()))
    return daily_rows + torch.stack(jacobians).unsqueeze(0)


def _legacy_direct_marginal_daily(model, data, *, quadrature_nodes=GAUSS_HERMITE_NODES):
    nodes_array, weights_array = np.polynomial.hermite.hermgauss(int(quadrature_nodes))
    nodes = torch.as_tensor(nodes_array, dtype=data.patient.dtype, device=data.patient.device)
    log_weights = torch.as_tensor(
        np.log(weights_array) - 0.5 * np.log(np.pi),
        dtype=data.patient.dtype,
        device=data.patient.device,
    )
    shock_nodes = np.sqrt(2.0) * model.day_shock_scale * nodes
    conditional = _legacy_direct_conditional_daily(model, data, shock_nodes)
    return torch.logsumexp(conditional + log_weights.unsqueeze(1), dim=0)


def test_bic_parameter_counts_are_identified_not_factor_coordinates():
    assert [effective_parameter_count(rank) for rank in (0, 1, 2)] == [61, 100, 137]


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


def test_inventory_phi_dimension_warm_start_copies_old_state_and_zero_initializes_new_coordinates():
    old = BoundedMDCEV(day_dim=22, rank=2)
    old.set_gumbel_scale(0.37)
    old.set_day_shock_scale(0.42)
    with torch.no_grad():
        old.phi_day.copy_(torch.arange(22, dtype=torch.float64))
        old.interaction_day.copy_(torch.arange(44, dtype=torch.float64).reshape(22, 2))
    warm = RankFit(
        rank=2,
        log_likelihood=0.0,
        bic=0.0,
        effective_parameters=134,
        allocated_parameters=138,
        gumbel_scale=0.37,
        gumbel_scale_near_boundary=False,
        day_shock_scale=0.42,
        day_shock_scale_near_zero=False,
        day_shock_scale_near_upper_boundary=False,
        gradient_inf=0.0,
        state_dict={name: value.detach().clone() for name, value in old.state_dict().items()},
        converged=True,
    )
    data = PackedMDCEVData.from_arrays(
        np.zeros((3, 17)),
        np.zeros((1, 23)),
        [0.0, 2.0, 20.0],
        [50.0],
        [0, 3],
    )
    fitted = fit_bounded_mdcev_rank(
        data,
        2,
        warm_start=warm,
        starts=1,
        adam_steps=0,
        lbfgs_steps=0,
        gradient_tolerance=np.inf,
    )
    np.testing.assert_array_equal(fitted.state_dict["phi_day"][:22], old.phi_day.detach())
    np.testing.assert_array_equal(fitted.state_dict["interaction_day"][:22], old.interaction_day.detach())
    assert float(fitted.state_dict["phi_day"][22]) == 0.0
    np.testing.assert_array_equal(fitted.state_dict["interaction_day"][22], np.zeros(2))
    np.testing.assert_allclose(fitted.gumbel_scale, 0.37, rtol=1e-12)
    np.testing.assert_allclose(fitted.day_shock_scale, 0.42, rtol=1e-12)


def test_bounded_likelihood_handles_zero_interior_and_cap_with_finite_gradient():
    patient = np.zeros((3, 17))
    day = np.zeros((1, OPERATIONAL_DAY_DIM))
    y = np.array([0.0, 2.0, 20.0])
    data = PackedMDCEVData.from_arrays(patient, day, y, [50.0], [0, 3])
    model = BoundedMDCEV(rank=2)
    likelihood = model.conditional_log_likelihood(data, day_shock=0.0)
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


def test_day_aggregated_likelihood_matches_legacy_values_and_all_gradients():
    rng = np.random.default_rng(20261130)
    data = PackedMDCEVData.from_arrays(
        rng.normal(size=(12, 17)),
        rng.normal(size=(4, OPERATIONAL_DAY_DIM)),
        [0.0, 1.5, 20.0, 3.0, 2.0, 0.0, 4.5, 20.0, 0.0, 20.0, 2.5, 5.0],
        [70.0, 75.0, 60.0, 90.0],
        [0, 4, 8, 8, 12],
    )
    model = BoundedMDCEV(rank=2, dtype=torch.float64)
    model.reset_parameters(seed=2718, scale=0.08)
    model.set_gumbel_scale(0.47)
    model.set_day_shock_scale(0.31)
    shock_nodes = torch.tensor([-0.43, 0.0, 0.57], dtype=torch.float64)

    aggregated_conditional = model._conditional_daily_log_likelihood(data, shock_nodes)
    aggregated_marginal = model.log_likelihood(data, reduction="none")
    aggregated_objective = aggregated_conditional.sum() + aggregated_marginal.sum()
    parameters = tuple(model.parameters())
    aggregated_gradients = torch.autograd.grad(aggregated_objective, parameters)

    legacy_conditional = _legacy_direct_conditional_daily(model, data, shock_nodes)
    legacy_marginal = _legacy_direct_marginal_daily(model, data)
    legacy_objective = legacy_conditional.sum() + legacy_marginal.sum()
    legacy_gradients = torch.autograd.grad(legacy_objective, parameters)

    assert aggregated_conditional.dtype == legacy_conditional.dtype == torch.float64
    assert aggregated_marginal.dtype == legacy_marginal.dtype == torch.float64
    torch.testing.assert_close(aggregated_conditional, legacy_conditional, rtol=2e-12, atol=2e-12)
    torch.testing.assert_close(aggregated_marginal, legacy_marginal, rtol=2e-12, atol=2e-12)
    for (name, _), aggregated_gradient, legacy_gradient in zip(
        model.named_parameters(),
        aggregated_gradients,
        legacy_gradients,
        strict=True,
    ):
        assert aggregated_gradient.dtype == legacy_gradient.dtype == torch.float64, name
        torch.testing.assert_close(aggregated_gradient, legacy_gradient, rtol=2e-10, atol=2e-10, msg=name)


def test_m1_day_state_and_inventory_affect_phi_but_not_gamma():
    model = BoundedMDCEV(rank=2, dtype=torch.float64)
    model.reset_parameters(seed=73, scale=0.05)
    patient = torch.linspace(-1.0, 1.0, 85, dtype=torch.float64).reshape(5, 17)
    baseline = torch.zeros(23, dtype=torch.float64)
    changed = baseline.clone()
    changed[[4, 17, 22]] = torch.tensor([1.0, -0.6, 1.4], dtype=torch.float64)

    gamma_baseline, phi_baseline = model.log_parameters(patient, baseline)
    gamma_changed, phi_changed = model.log_parameters(patient, changed)

    torch.testing.assert_close(gamma_baseline, gamma_changed, rtol=0.0, atol=0.0)
    assert not torch.allclose(phi_baseline, phi_changed)


def test_bounded_likelihood_uses_estimated_nonunit_gumbel_scale():
    patient = np.zeros((3, 17))
    day = np.zeros((1, OPERATIONAL_DAY_DIM))
    y = np.array([0.0, 2.0, 20.0])
    data = PackedMDCEVData.from_arrays(patient, day, y, [50.0], [0, 3])
    model = BoundedMDCEV(rank=2)
    scale = 1.5
    model.set_gumbel_scale(scale)
    likelihood = model.conditional_log_likelihood(data, day_shock=0.0)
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


def test_shared_day_shock_marginal_likelihood_matches_independent_integration():
    patient = np.zeros((3, 17))
    day = np.zeros((1, OPERATIONAL_DAY_DIM))
    y = np.array([0.0, 2.0, 20.0])
    data = PackedMDCEVData.from_arrays(patient, day, y, [50.0], [0, 3])
    model = BoundedMDCEV(rank=0)
    gumbel_scale, day_scale = 1.25, 0.42
    model.set_gumbel_scale(gumbel_scale)
    model.set_day_shock_scale(day_scale)

    marginal = model.log_likelihood(data)
    shadow = 280.0 / (50.0 - y.sum())
    base = np.log(shadow) + np.log1p(y)
    log_jacobian = -np.log(3.0) + np.log1p(3.0 / (50.0 - y.sum()))

    def integrand(eta):
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            z = (base - eta) / gumbel_scale + np.euler_gamma
            conditional = (
                log_jacobian
                - np.exp(-z[0])
                - np.exp(-z[1])
                - z[1]
                - np.log(gumbel_scale)
                + np.log1p(-np.exp(-np.exp(-z[2])))
            )
            density = np.exp(-0.5 * (eta / day_scale) ** 2) / (np.sqrt(2.0 * np.pi) * day_scale)
            return np.exp(conditional) * density

    expected, error = quad(integrand, -np.inf, np.inf, epsabs=1e-11, epsrel=1e-11, limit=200)
    assert error < 1e-9 and expected > 0
    np.testing.assert_allclose(float(marginal.detach()), np.log(expected), rtol=2e-8, atol=2e-8)
    (-marginal).backward()
    assert torch.isfinite(model.gumbel_scale_logit.grad)
    assert torch.isfinite(model.day_shock_scale_logit.grad)


def test_near_zero_day_shock_recovers_conditional_likelihood():
    data = PackedMDCEVData.from_arrays(
        np.zeros((3, 17)),
        np.zeros((1, OPERATIONAL_DAY_DIM)),
        [0.0, 2.0, 20.0],
        [50.0],
        [0, 3],
    )
    model = BoundedMDCEV(rank=0)
    model.set_day_shock_scale(1.01e-4)
    conditional = model.conditional_log_likelihood(data, day_shock=0.0)
    marginal = model.log_likelihood(data)
    np.testing.assert_allclose(float(marginal.detach()), float(conditional.detach()), rtol=0, atol=2e-8)


def test_formal_quadrature_is_accurate_at_realistic_daily_cardinality():
    n_patients = 100
    y = np.zeros(n_patients)
    y[:20] = np.tile([1.0, 2.0, 3.0, 4.0], 5)
    data = PackedMDCEVData.from_arrays(
        np.zeros((n_patients, 17)),
        np.zeros((1, OPERATIONAL_DAY_DIM)),
        y,
        [500.0],
        [0, n_patients],
    )
    model = BoundedMDCEV(rank=0)
    model.set_gumbel_scale(0.38)
    model.set_day_shock_scale(0.50)
    marginal = float(model.log_likelihood(data, quadrature_nodes=GAUSS_HERMITE_NODES).detach())

    normalizer = np.log(np.sqrt(2.0 * np.pi) * 0.50)

    def log_integrand(eta):
        conditional = float(model.conditional_log_likelihood(data, day_shock=eta).detach())
        return conditional - 0.5 * (eta / 0.50) ** 2 - normalizer

    grid = np.linspace(-3.0, 3.0, 1201)
    shift = max(log_integrand(value) for value in grid)
    integral, error = quad(
        lambda eta: np.exp(log_integrand(eta) - shift),
        -np.inf,
        np.inf,
        epsabs=1e-10,
        epsrel=1e-10,
        limit=300,
    )
    expected = np.log(integral) + shift
    assert error < 1e-8
    np.testing.assert_allclose(marginal, expected, rtol=0, atol=0.02)


def test_centered_gumbel_draw_respects_scale_and_mean():
    scale = 0.37
    values = draw_centered_gumbel(np.random.default_rng(31), 200_000, scale=scale)
    assert abs(values.mean()) < 0.004
    np.testing.assert_allclose(values.std(), np.pi * scale / np.sqrt(6), rtol=0.015)
    with pytest.raises(ValueError, match="scale"):
        draw_centered_gumbel(np.random.default_rng(1), 1, scale=0.0)


def test_batched_linear_allocator_matches_scalar_kkt_with_slack_binding_and_empty_paths():
    counts = np.array([3, 2, 0, 4])
    inventory = np.array([20.0, 1.5, 7.0, 0.0])
    gamma = np.array([0.7, 1.2, 2.0, 0.6, 1.5, 1.0, 0.5, 2.0, 0.8])
    phi = np.array([0.2, 1.3, 2.1, 8.0, 4.0, 1.1, 3.0, 2.2, 5.0])
    actual = generator_mech._allocate_linear_batch(gamma, phi, counts, inventory)
    offsets = np.r_[0, np.cumsum(counts)]
    expected = [
        allocate_linear_mdcev(gamma[offsets[j] : offsets[j + 1]], phi[offsets[j] : offsets[j + 1]], inventory[j])
        for j in range(len(counts))
    ]
    np.testing.assert_allclose(actual[0], np.concatenate([item[0] for item in expected]), atol=1e-10)
    np.testing.assert_allclose(actual[1], [item[1] for item in expected], atol=1e-10)
    np.testing.assert_allclose(actual[2], [item[2] for item in expected], atol=1e-10)


def test_day_shock_draw_respects_normal_scale_and_mean():
    scale = 0.41
    values = draw_day_shock(np.random.default_rng(37), 200_000, scale=scale)
    assert abs(values.mean()) < 0.004
    np.testing.assert_allclose(values.std(), scale, rtol=0.01)
    with pytest.raises(ValueError, match="scale"):
        draw_day_shock(np.random.default_rng(1), 1, scale=-0.1)


def test_cap_survival_and_gamma_algebra_remain_stable_at_extreme_predictors():
    data = PackedMDCEVData.from_arrays(
        np.zeros((1, 17)),
        np.zeros((1, OPERATIONAL_DAY_DIM)),
        [20.0],
        [50.0],
        [0, 1],
    )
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


def _write_cutoff_processed(path):
    path.mkdir()
    schema = {
        "order_num_cols": PATIENT_FEATURES,
        "order_cat_cols": [],
        "day_feature_cols": [
            "dow_sin",
            "dow_cos",
            "doy_sin",
            "doy_cos",
            "is_weekend",
            "n_orders",
            "hb_mean",
            "hb_p10",
            "hct_mean",
            "hct_p10",
            "request_use_sum",
            "request_use_p90",
            "request_reserve_sum",
            "request_reserve_p90",
            "past_D_lag1",
            "past_D_roll7_mean",
            "past_D_roll7_std",
            "past_D_lag7",
            "past_D_new_lag1",
            "past_D_new_roll7_mean",
            "past_new_applications_count_lag1",
            "past_new_applications_count_roll7_mean",
        ],
        "daily_table": "daily_features.csv",
        "mdcev_patient_day_table": "mdcev_patient_days.csv",
        "temporal": {"pipeline_sha256": "test-pipeline"},
    }
    (path / "data_feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (path / "manifest.json").write_text("{}", encoding="utf-8")
    daily = pd.DataFrame(
        {
            "decision_day": ["2018-12-31", "2019-01-01"],
            "split": ["train", "train"],
            "supervised_eligible": [True, True],
            "D": [2.0, 3.0],
            "It": [20.0, 25.0],
            **{column: [0.0, 1.0] for column in schema["day_feature_cols"]},
        }
    )
    daily.to_csv(path / "daily_features.csv", index=False)
    patient_template = {column: [0.0, 1.0] for column in PATIENT_FEATURES}
    patient_template["delta"] = [1.0, 1.0]
    patient_template["request_use"] = [2.0, 3.0]
    patient_template["hb"] = [100.0, 110.0]
    patient_template["hct"] = [30.0, 33.0]
    patient_template["age"] = [50.0, 60.0]
    patient_template["alt"] = [20.0, 25.0]
    patients = pd.DataFrame(
        {
            "decision_day": ["2018-12-31", "2019-01-01"],
            "order_key": ["a", "b"],
            "real_demand": [2.0, 3.0],
            "order_label_observed": [True, True],
            "split": ["train", "train"],
            "supervised_eligible": [True, True],
            **patient_template,
        }
    )
    patients.to_csv(path / "mdcev_patient_days.csv", index=False)


def test_calibration_train_end_filters_in_memory_and_records_actual_endpoint(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    _write_cutoff_processed(processed)
    base = _toy_calibration()
    captured = {}

    def capture_lag(cls, daily):
        captured["lag_days"] = daily["decision_day"].dt.date.astype(str).tolist()
        return base.lag

    def capture_counts(cls, daily, patients):
        captured["count_days"] = daily["decision_day"].dt.date.astype(str).tolist()
        captured["patient_days"] = patients["decision_day"].dt.date.astype(str).tolist()
        return base.counts

    monkeypatch.setattr(LagStateModel, "fit", classmethod(capture_lag))
    monkeypatch.setattr(CountModel, "fit", classmethod(capture_counts))
    monkeypatch.setattr(PatientFeatureModel, "fit", classmethod(lambda cls, frame: base.patients))
    monkeypatch.setattr(InventoryModel, "fit", classmethod(lambda cls, values: base.inventory))

    calibration = MECHCalibration.fit(processed, train_end="2018-12-31")

    assert captured == {
        "lag_days": ["2018-12-31"],
        "count_days": ["2018-12-31"],
        "patient_days": ["2018-12-31"],
    }
    assert calibration.metadata["train_start"] == "2018-12-31"
    assert calibration.metadata["train_end"] == "2018-12-31"
    assert not (processed / "2013-2018").exists()


def test_packed_training_data_infers_cutoff_from_calibration(tmp_path):
    processed = tmp_path / "processed"
    _write_cutoff_processed(processed)
    calibration = _toy_calibration()
    calibration.metadata["train_end"] = "2018-12-31"

    packed = packed_linear_mdcev_training_data(processed, calibration)

    assert packed.n_days == 1
    assert packed.n_patients == 1
    np.testing.assert_allclose(packed.y.detach().cpu().numpy(), [2.0])
    np.testing.assert_allclose(packed.inventory.detach().cpu().numpy(), [20.0])


def test_mdcev_day_standardization_appends_inventory_without_changing_raw_units():
    calibration = _toy_calibration()
    operational = np.vstack([np.zeros(22), np.ones(22)])
    raw_inventory = np.array([300.0, 315.0])
    standardized = calibration.standardize_mdcev_day(operational, raw_inventory)
    assert standardized.shape == (2, 23)
    np.testing.assert_array_equal(standardized[:, :22], operational)
    np.testing.assert_allclose(standardized[:, -1], [0.0, 1.0])
    np.testing.assert_array_equal(raw_inventory, [300.0, 315.0])


def test_calibration_roundtrip_and_compact_generation_are_reproducible(tmp_path, monkeypatch):
    calibration = _toy_calibration()
    calibration_path = tmp_path / "calibration.json"
    calibration.save(calibration_path)
    restored = MECHCalibration.load(calibration_path)
    model = LinearOutsideMDCEV(rank=0)
    model.set_gumbel_scale(0.37)
    model.set_day_shock_scale(0.42)
    fit = MECHMDCEVFit(
        0,
        {k: v.detach().numpy() for k, v in model.state_dict().items()},
        [],
        restored.fingerprint(),
        gumbel_scale=0.37,
        day_shock_scale=0.42,
        gumbel_scale_mode="estimated_mle",
    )
    fit_path = tmp_path / "mdcev_fit.npz"
    fit.save(fit_path)
    fit = MECHMDCEVFit.load(fit_path)
    assert fit.phi_day_dimension == 22
    np.testing.assert_allclose(fit.gumbel_scale, 0.37, rtol=1e-12)
    assert fit.gumbel_scale_mode == "estimated_mle"
    np.testing.assert_allclose(fit.day_shock_scale, 0.42, rtol=1e-12)
    assert fit.day_shock_scale_mode == "normal_estimated_mle"
    np.testing.assert_allclose(float(fit.build_model().gumbel_scale.detach()), 0.37, rtol=1e-12)
    np.testing.assert_allclose(float(fit.build_model().day_shock_scale.detach()), 0.42, rtol=1e-12)

    captured_scales = []
    captured_day_scales = []

    def capture_gumbel_scale(rng, size, scale=1.0):
        captured_scales.append(float(scale))
        return draw_centered_gumbel(rng, size, scale=scale)

    def capture_day_scale(rng, size, scale):
        captured_day_scales.append(float(scale))
        return draw_day_shock(rng, size, scale=scale)

    monkeypatch.setattr(generator_mech, "draw_centered_gumbel", capture_gumbel_scale)
    monkeypatch.setattr(generator_mech, "draw_day_shock", capture_day_scale)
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
        assert np.all(a.allocations >= 0)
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
    tabular = PsiFeatures().fit(data)
    train_daily = data.daily_split("train")
    transformed = tabular.transform(data, train_daily)
    assert transformed.shape == (4, 22)
    changed_inventory = train_daily.copy()
    changed_inventory["It"] = changed_inventory["It"] + 1000.0
    np.testing.assert_array_equal(transformed, tabular.transform(data, changed_inventory))
    assert not list(output.glob("*.raw"))
    manifest = json.loads((output / "generation.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "MDCEV-Based Empirically Calibrated Hierarchical DGP"
    np.testing.assert_allclose(manifest["gumbel_scale"], 0.37, rtol=1e-12)
    assert manifest["gumbel_scale_mode"] == "estimated_mle"
    np.testing.assert_allclose(manifest["day_shock_scale"], 0.42, rtol=1e-12)
    np.testing.assert_allclose(manifest["day_shock_variance"], 0.42**2, rtol=1e-12)
    assert manifest["day_shock_scale_mode"] == "normal_estimated_mle"
    assert manifest["gauss_hermite_nodes"] == DEFAULT_QUADRATURE_NODES == 61
    assert manifest["phi_day_dim"] == 22
    assert manifest["outside_good"] == "linear"
    assert manifest["inventory_enters_phi"] is False
    assert manifest["hospital_target_inventory"] is None
    assert manifest["patient_allocation_cap"] is None
    assert manifest["gamma_intercept_mode"] == "estimated_mle"
    assert manifest["gamma_intercept_anchor"] is None
    assert manifest["blood_center_decision_target"]["symbol"] == "G"
    assert manifest["blood_center_decision_target"]["part_of_hospital_allocation"] is False
    assert captured_scales and set(np.round(captured_scales, 12)) == {0.37}
    assert captured_day_scales and set(np.round(captured_day_scales, 12)) == {0.42}
    schema = json.loads((output / "data_feature_schema.json").read_text(encoding="utf-8"))
    assert schema["demand_grid_step"] is None
    assert schema["patient_dose_cap"] is None


def test_packed_wrapper_inherits_calibration_training_cutoff(monkeypatch):
    calibration = _toy_calibration()
    sentinel = object()
    captured = {}

    def capture(processed, fitted, *, train_end):
        captured.update(processed=processed, calibration=fitted, train_end=train_end)
        return sentinel

    monkeypatch.setattr(generator_mech, "packed_linear_mdcev_training_data", capture)

    result = generator_mech.packed_mdcev_training_data("processed", calibration)

    assert result is sentinel
    assert captured == {
        "processed": "processed",
        "calibration": calibration,
        "train_end": calibration.metadata["train_end"],
    }


def test_fit_wrapper_preserves_arbitrary_selected_rank_and_warm_start_scale(monkeypatch):
    calibration = _toy_calibration()
    model = LinearOutsideMDCEV(rank=4)
    model.set_gumbel_scale(0.61)
    model.set_day_shock_scale(0.27)
    warm_artifact = MECHMDCEVFit(
        selected_rank=4,
        state={name: value.detach().numpy() for name, value in model.state_dict().items()},
        diagnostics=[],
        calibration_fingerprint=calibration.fingerprint(),
        gumbel_scale=0.61,
        day_shock_scale=0.27,
        gumbel_scale_mode="estimated_mle",
    )
    packed = PackedLinearMDCEVData.from_arrays(
        np.zeros((1, 17)),
        np.zeros((1, 22)),
        [0.0],
        [10.0],
        [0, 1],
    )
    captured = {}

    def capture_fit(data, *, rank, warm_start, **options):
        captured["data"] = data
        captured["rank"] = rank
        captured["warm_start"] = warm_start
        return warm_start

    monkeypatch.setattr(generator_mech, "packed_mdcev_training_data", lambda *_: packed)
    monkeypatch.setattr(generator_mech, "fit_linear_mdcev_rank", capture_fit)
    fitted = generator_mech.fit_mdcev_from_processed(
        "unused",
        calibration,
        ranks=(4,),
        warm_start_fit=warm_artifact,
    )
    assert captured["data"] is packed and captured["rank"] == 4
    assert captured["warm_start"].rank == 4
    assert captured["warm_start"].gumbel_scale_mode == "estimated_mle"
    assert fitted.gumbel_scale_mode == "estimated_mle"


def test_fit_wrapper_rejects_rank_search_or_invalid_rank():
    calibration = _toy_calibration()
    with pytest.raises(ValueError, match="exactly one"):
        generator_mech.fit_mdcev_from_processed("unused", calibration, ranks=(0, 1))
    with pytest.raises(ValueError, match="outside"):
        generator_mech.fit_mdcev_from_processed("unused", calibration, ranks=(18,))


def test_one_shared_day_shock_is_repeated_within_each_conditional_path(monkeypatch):
    calibration = _toy_calibration()
    model = LinearOutsideMDCEV(rank=0)
    model.set_gumbel_scale(0.37)
    model.set_day_shock_scale(0.40)
    fit = MECHMDCEVFit(
        0,
        {k: v.detach().numpy() for k, v in model.state_dict().items()},
        [],
        calibration.fingerprint(),
        gumbel_scale=0.37,
        day_shock_scale=0.40,
        gumbel_scale_mode="estimated_mle",
    )
    dgp = MECHDGP(calibration, fit)
    requested_day_shocks = []

    def deterministic_day_shocks(rng, size, scale):
        requested_day_shocks.append((int(size), float(scale)))
        return np.arange(int(size), dtype=float)

    monkeypatch.setattr(generator_mech, "draw_day_shock", deterministic_day_shocks)
    monkeypatch.setattr(
        generator_mech,
        "draw_centered_gumbel",
        lambda rng, size, scale=1.0: np.zeros(size, dtype=float),
    )
    dgp.sample(3, seed=11, chunk_days=3)
    assert requested_day_shocks == [(3, 0.40)]

    original_allocate = generator_mech._allocate_linear_batch
    captured = []

    def capture_allocation(gamma, phi, counts, inventory, **kwargs):
        captured.append((np.asarray(phi).copy(), np.asarray(counts).copy(), np.asarray(inventory).copy()))
        return original_allocate(gamma, phi, counts, inventory, **kwargs)

    requested_day_shocks.clear()
    monkeypatch.setattr(generator_mech, "_allocate_linear_batch", capture_allocation)
    existing = np.zeros((3, len(PATIENT_FEATURES)), dtype=float)
    dgp.simulate_conditional_demand(existing, np.zeros(22), 300.0, draws=4, seed=19, chunk_paths=4)
    assert requested_day_shocks == [(4, 0.40)]
    assert len(captured) == 1
    phi, counts, raw_inventory = captured[0]
    np.testing.assert_array_equal(raw_inventory, np.full(4, 300.0))
    offsets = np.r_[0, np.cumsum(counts)]
    existing_log_phi = []
    for path in range(4):
        values = np.log(phi[offsets[path] : offsets[path] + len(existing)])
        np.testing.assert_allclose(values, values[0], atol=1e-12)
        existing_log_phi.append(values[0])
    np.testing.assert_allclose(np.diff(existing_log_phi), np.ones(3), atol=1e-12)

    requested_day_shocks.clear()
    dgp.simulate_conditional_demand(existing, np.zeros(22), 315.0, draws=4, seed=19, chunk_paths=4)
    assert requested_day_shocks == [(4, 0.40)]
    phi_high_inventory, counts_high_inventory, raw_high_inventory = captured[1]
    np.testing.assert_array_equal(counts_high_inventory, counts)
    np.testing.assert_array_equal(raw_high_inventory, np.full(4, 315.0))
    np.testing.assert_allclose(phi_high_inventory, phi, rtol=1e-12)


def test_bounded_legacy_mdcev_artifact_is_rejected_by_current_loader(tmp_path):
    calibration = _toy_calibration()
    model = BoundedMDCEV(day_dim=22, rank=0)
    state = {
        k: v.detach().numpy()
        for k, v in model.state_dict().items()
        if k not in {"gumbel_scale_logit", "day_shock_scale_logit"}
    }
    legacy = generator_mech.LegacyBoundedMDCEVFit(0, state, [], calibration.fingerprint())
    path = tmp_path / "legacy_fit.npz"
    legacy.save(path)
    with pytest.raises(ValueError, match="Incompatible linear MDCEV metadata"):
        MECHMDCEVFit.load(path)
