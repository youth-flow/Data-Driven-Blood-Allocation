import math

import numpy as np
import pytest
import torch
import axid_synthetic.linear_mdcev as linear_module

from axid_synthetic.linear_mdcev import (
    LinearMDCEVFit,
    LinearOutsideMDCEV,
    LinearRankFit,
    PackedLinearMDCEVData,
    allocate_linear_mdcev,
    effective_parameter_count,
    quadrature_convergence,
)


def _small_data() -> PackedLinearMDCEVData:
    patient = np.asarray(
        [
            [0.2, -0.1],
            [1.0, 0.4],
            [-0.4, 0.6],
            [0.3, 0.8],
            [-0.7, -0.2],
        ],
        dtype=float,
    )
    day = np.asarray([[0.1, -0.2, 0.4], [-0.5, 0.3, 0.2]], dtype=float)
    y = np.asarray([0.0, 1.5, 0.5, 0.0, 2.0], dtype=float)
    return PackedLinearMDCEVData.from_arrays(
        patient,
        day,
        y,
        inventory=np.asarray([20.0, 25.0]),
        offsets=np.asarray([0, 3, 5]),
    )


def _model(rank: int = 1) -> LinearOutsideMDCEV:
    model = LinearOutsideMDCEV(patient_dim=2, day_dim=3, rank=rank)
    with torch.no_grad():
        model.gamma_intercept.fill_(0.3)
        model.gamma_patient.copy_(torch.tensor([0.1, -0.2], dtype=torch.float64))
        model.phi_intercept.fill_(-0.5)
        model.phi_patient.copy_(torch.tensor([0.4, -0.3], dtype=torch.float64))
        model.phi_day.copy_(torch.tensor([0.2, -0.1, 0.3], dtype=torch.float64))
        model.set_gumbel_scale(0.8)
        model.set_day_shock_scale(0.25)
        if rank:
            model.interaction_patient.copy_(torch.tensor([[0.1], [-0.05]], dtype=torch.float64))
            model.interaction_day.copy_(torch.tensor([[0.2], [0.1], [-0.1]], dtype=torch.float64))
    return model


def test_effective_parameter_count_current_rank_two() -> None:
    assert effective_parameter_count(2, 17, 22) == 134


def test_linear_allocation_slack_and_binding() -> None:
    gamma = np.asarray([2.0, 1.0, 3.0])
    phi = np.asarray([2.0, 0.5, 1.5])
    slack_y, slack_r, slack_lambda = allocate_linear_mdcev(gamma, phi, inventory=20.0)
    np.testing.assert_allclose(slack_y, [2.0, 0.0, 1.5])
    assert math.isclose(slack_r, 16.5)
    assert slack_lambda == 1.0

    bound_y, bound_r, bound_lambda = allocate_linear_mdcev(gamma, phi, inventory=2.0)
    assert bound_r == 0.0
    assert bound_lambda > 1.0
    assert math.isclose(float(bound_y.sum()), 2.0, rel_tol=0, abs_tol=1e-9)
    assert np.all(bound_y >= 0)


def test_aggregated_conditional_likelihood_matches_patient_product() -> None:
    data = _small_data()
    model = _model()
    eta = 0.17
    aggregated = model.conditional_daily_log_likelihood(data, eta)

    log_gamma, v, day_index = model._patient_parameters(data)
    sigma = model.gumbel_scale
    brute = torch.zeros(data.n_days, dtype=torch.float64)
    for i in range(data.n_patients):
        if data.y[i] == 0:
            z = (-v[i] - eta) / sigma
            term = -torch.exp(-(z + float(np.euler_gamma)))
        else:
            ell = torch.log1p(data.y[i] / torch.exp(log_gamma[i]))
            z = (ell - v[i] - eta) / sigma
            log_pdf = -(z + float(np.euler_gamma)) - torch.exp(-(z + float(np.euler_gamma)))
            term = log_pdf - torch.log(sigma) - torch.log(torch.exp(log_gamma[i]) + data.y[i])
        brute[day_index[i]] += term
    torch.testing.assert_close(aggregated, brute, rtol=1e-12, atol=1e-12)


def test_marginal_likelihood_gradient_and_quadrature_converge() -> None:
    data = _small_data()
    model = _model()
    objective = model.log_likelihood(data, quadrature_nodes=61)
    objective.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    values = quadrature_convergence(model, data, nodes=(31, 61, 101), observation_bin_width=None)
    assert abs(values[61] - values[101]) < 1e-9
    assert abs(values[31] - values[101]) < 1e-7


def test_grouped_likelihood_matches_gumbel_interval_probabilities() -> None:
    data = _small_data()
    model = _model()
    eta = 0.13
    grouped = model.grouped_conditional_daily_log_likelihood(data, eta, bin_width=0.5)
    log_gamma, v, day_index = model._patient_parameters(data)
    sigma = model.gumbel_scale
    brute = torch.zeros(data.n_days, dtype=torch.float64)
    for i in range(data.n_patients):
        lower = 0.0 if data.y[i] <= 0.5 else float(data.y[i]) - 0.25
        upper = 0.0 if data.y[i] == 0 else float(data.y[i]) + 0.25
        z_upper = (torch.log1p(torch.tensor(upper) / torch.exp(log_gamma[i])) - v[i] - eta) / sigma
        log_f_upper = -torch.exp(-(z_upper + float(np.euler_gamma)))
        if data.y[i] == 0:
            term = log_f_upper
        else:
            z_lower = (torch.log1p(torch.tensor(lower) / torch.exp(log_gamma[i])) - v[i] - eta) / sigma
            log_f_lower = -torch.exp(-(z_lower + float(np.euler_gamma)))
            term = log_f_upper + torch.log1p(-torch.exp(log_f_lower - log_f_upper))
        brute[day_index[i]] += term
    torch.testing.assert_close(grouped, brute, rtol=1e-11, atol=1e-11)


def test_grouped_categories_partition_corner_and_positive_support() -> None:
    model = LinearOutsideMDCEV(patient_dim=1, day_dim=1, rank=0)
    with torch.no_grad():
        model.gamma_intercept.fill_(math.log(2.0))
        model.phi_intercept.fill_(0.2)
        model.set_gumbel_scale(0.7)
    probabilities = []
    grid = np.arange(0.0, 10.0 + 0.5, 0.5)
    for observed in grid:
        data = PackedLinearMDCEVData.from_arrays(
            patient=np.zeros((1, 1)),
            day=np.zeros((1, 1)),
            y=np.asarray([observed]),
            inventory=np.asarray([20.0]),
            offsets=np.asarray([0, 1]),
        )
        log_probability = model.grouped_conditional_daily_log_likelihood(data, 0.0, bin_width=0.5)[0]
        probabilities.append(float(torch.exp(log_probability).detach()))
    gamma = math.exp(float(model.gamma_intercept.detach()))
    sigma = float(model.gumbel_scale.detach())
    upper = grid[-1] + 0.25
    z_upper = (math.log1p(upper / gamma) - float(model.phi_intercept.detach())) / sigma
    cdf_upper = math.exp(-math.exp(-(z_upper + float(np.euler_gamma))))
    tail = 1.0 - cdf_upper
    assert math.isclose(sum(probabilities) + tail, 1.0, rel_tol=0, abs_tol=2e-12)


def test_slack_likelihood_rejects_binding_observation() -> None:
    data = _small_data()
    binding = PackedLinearMDCEVData(
        patient=data.patient,
        day=data.day,
        y=data.y,
        inventory=torch.tensor([2.0, 2.0], dtype=torch.float64),
        offsets=data.offsets,
    )
    model = _model()
    try:
        model.log_likelihood(binding)
    except ValueError as exc:
        assert "sum(Y) < inventory" in str(exc)
    else:
        raise AssertionError("Binding observations must not enter the slack likelihood")


@pytest.mark.parametrize(
    "anchor_mode",
    ["fixed_validation_selected_anchor", "fixed_empirical_anchor"],
)
def test_linear_fit_artifact_roundtrip(tmp_path, anchor_mode) -> None:
    model = LinearOutsideMDCEV(patient_dim=17, day_dim=22, rank=2)
    model.reset_parameters(seed=19)
    with torch.no_grad():
        model.gamma_intercept.fill_(math.log(4.0))
    fitted = LinearRankFit(
        rank=2,
        log_likelihood=-123.0,
        bic=321.0,
        effective_parameters=133,
        allocated_parameters=model.allocated_parameter_count,
        gumbel_scale=float(model.gumbel_scale.detach()),
        gumbel_scale_mode="fixed_identification_normalization",
        day_shock_scale=float(model.day_shock_scale.detach()),
        gradient_inf=1e-6,
        quadrature_error_per_day=1e-10,
        observation_bin_width=0.5,
        state_dict={name: value.detach().clone() for name, value in model.state_dict().items()},
        converged=True,
        gamma_intercept_mode=anchor_mode,
        gamma_intercept_anchor=4.0,
    )
    artifact = LinearMDCEVFit.from_rank_fit(fitted, "a" * 64)
    path = tmp_path / "linear_fit.npz"
    artifact.save(path)
    restored = LinearMDCEVFit.load(path)
    assert restored.outside_good == "linear"
    assert restored.inventory_enters_phi is False
    assert restored.patient_allocation_cap is None
    assert restored.hospital_target_inventory is None
    assert restored.phi_day_dimension == 22
    assert restored.selected_rank == 2
    assert restored.gamma_intercept_mode == anchor_mode
    assert restored.gamma_intercept_anchor == 4.0
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(restored.build_model().state_dict()[name], expected)


def test_fixed_gamma_anchor_must_match_model_state(tmp_path) -> None:
    model = LinearOutsideMDCEV(patient_dim=17, day_dim=22, rank=0)
    model.set_gumbel_scale(1.0)
    fit = LinearMDCEVFit(
        selected_rank=0,
        state={name: value.detach().numpy() for name, value in model.state_dict().items()},
        diagnostics=[],
        calibration_fingerprint="a" * 64,
        gumbel_scale=float(model.gumbel_scale.detach()),
        day_shock_scale=float(model.day_shock_scale.detach()),
        gamma_intercept_mode="fixed_validation_selected_anchor",
        gamma_intercept_anchor=4.0,
    )
    with pytest.raises(ValueError, match="gamma anchor"):
        fit.save(tmp_path / "bad_anchor.npz")


def test_new_fixed_gamma_fit_uses_validation_selected_mode() -> None:
    fitted = linear_module.fit_linear_mdcev_rank(
        _small_data(),
        rank=0,
        starts=1,
        adam_steps=0,
        lbfgs_steps=0,
        quadrature_nodes=7,
        validation_nodes=9,
        fixed_gamma_intercept=math.log(4.0),
    )

    assert fitted.gamma_intercept_mode == "fixed_validation_selected_anchor"
    assert fitted.gamma_intercept_anchor == pytest.approx(4.0)


def test_rank_expansion_keeps_new_bilinear_channel_nonzero() -> None:
    rank_one = LinearOutsideMDCEV(patient_dim=2, day_dim=3, rank=1)
    rank_one.reset_parameters(seed=7)
    fitted = LinearRankFit(
        rank=1,
        log_likelihood=-1.0,
        bic=2.0,
        effective_parameters=10,
        allocated_parameters=rank_one.allocated_parameter_count,
        gumbel_scale=1.0,
        gumbel_scale_mode="fixed_identification_normalization",
        day_shock_scale=float(rank_one.day_shock_scale.detach()),
        gradient_inf=0.0,
        quadrature_error_per_day=0.0,
        observation_bin_width=0.5,
        state_dict={name: value.detach().clone() for name, value in rank_one.state_dict().items()},
        converged=True,
    )
    rank_two = LinearOutsideMDCEV(patient_dim=2, day_dim=3, rank=2)
    rank_two.reset_parameters(seed=11)
    linear_module._load_nested_warm_start(rank_two, fitted)
    torch.testing.assert_close(rank_two.interaction_patient[:, 0], rank_one.interaction_patient[:, 0])
    torch.testing.assert_close(rank_two.interaction_day[:, 0], rank_one.interaction_day[:, 0])
    assert float(rank_two.interaction_patient[:, 1].detach().abs().sum()) > 0
    assert float(rank_two.interaction_day[:, 1].detach().abs().sum()) > 0
