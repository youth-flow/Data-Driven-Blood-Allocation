import math

import pytest
import torch

from dat_study.controlled_mdcev_models import (
    DAT_VARIANTS,
    DATBackbone,
    DayBackbone,
    FlatPTO,
    PoolingSetBackbone,
    SetBackbone,
    build_backbone,
    build_day_qr_model,
    build_pooling_set_pto_model,
    build_pto_model,
    build_pooling_set_qr_model,
    build_qr_model,
    flat_pto_loss,
    information_controls,
    parameter_count,
    pto_nll,
    pto_quantile,
)


def _batch(rows=4, patients=5):
    generator = torch.Generator().manual_seed(91)
    summary = torch.randn(rows, 6, generator=generator)
    tokens = torch.randn(rows, patients, 3, generator=generator)
    mask = torch.ones(rows, patients, dtype=torch.bool)
    if patients:
        mask[0] = False
        mask[1, -2:] = False
    return summary, tokens, mask


@pytest.mark.parametrize(
    ("kind", "qr_parameters", "pto_parameters"),
    (("nn", 1_313, 1_314), ("set", 8_737, 8_738), ("dat", 15_329, 15_330)),
)
def test_frozen_parameter_counts(kind, qr_parameters, pto_parameters):
    assert parameter_count(build_qr_model(kind)) == qr_parameters
    assert parameter_count(build_pto_model(kind, "normal", 1e-4)) == pto_parameters
    assert parameter_count(build_pto_model(kind, "lognormal", 1e-4)) == pto_parameters


def test_day_nn_is_direct_three_feature_model():
    summary, tokens, mask = _batch()
    model = build_day_qr_model(initial_quantile=2.0).eval()

    assert isinstance(model.backbone, DayBackbone)
    assert model.backbone.encoder[0].in_features == 3
    assert parameter_count(model) == 1_217

    expected = model.backbone(summary, tokens, mask)
    direct_day = summary[:, :3].clone()
    assert torch.equal(expected, model.backbone(direct_day))
    assert model(direct_day).shape == (len(summary),)

    changed_aggregates = summary.clone()
    changed_aggregates[:, 3:] += 1e6
    assert torch.equal(
        expected,
        model.backbone(changed_aggregates, tokens + 1e6, ~mask),
    )

    changed_n = summary.clone()
    changed_n[:, 2] += 1.0
    assert not torch.equal(expected, model.backbone(changed_n, tokens, mask))


def test_no_state_patient_has_one_learned_constant_query():
    assert parameter_count(build_qr_model("dat", variant="no_state_patient")) == 15_361
    assert parameter_count(build_pto_model("dat", "normal", 1e-4, variant="no_state_patient")) == 15_362


@pytest.mark.parametrize("variant", sorted(DAT_VARIANTS))
def test_dat_is_permutation_invariant_in_every_variant(variant):
    summary, tokens, mask = _batch()
    order = torch.tensor([3, 0, 4, 1, 2])
    model = DATBackbone(variant=variant).eval()
    expected = model(summary, tokens, mask)
    actual = model(summary, tokens[:, order], mask[:, order])
    # Float32 reductions may differ by a few ulps when the summation order is
    # permuted; this checks mathematical invariance without demanding bitwise
    # equality from a non-associative reduction.
    assert torch.allclose(actual, expected, atol=5e-6, rtol=5e-6)


def test_set_is_permutation_invariant():
    summary, tokens, mask = _batch()
    order = torch.tensor([3, 0, 4, 1, 2])
    model = SetBackbone().eval()
    assert torch.allclose(
        model(summary, tokens, mask),
        model(summary, tokens[:, order], mask[:, order]),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("pooling", ("sum", "sqrt", "mean"))
def test_pooling_set_is_invariant_masked_and_day_only(pooling):
    summary, tokens, mask = _batch()
    model = PoolingSetBackbone(pooling).eval()
    order = torch.tensor([3, 0, 4, 1, 2])
    expected = model(summary, tokens, mask)
    assert torch.allclose(
        expected,
        model(summary, tokens[:, order], mask[:, order]),
        atol=5e-6,
        rtol=5e-6,
    )

    changed_tokens = tokens.clone()
    changed_tokens[~mask] = 1e6
    changed_summary = summary.clone()
    changed_summary[:, 3:] += 1e6
    assert torch.allclose(
        expected,
        model(changed_summary, changed_tokens, mask),
        atol=1e-6,
        rtol=1e-6,
    )


def test_pooling_set_variants_differ_only_by_registered_cardinality_scaling():
    summary, tokens, mask = _batch(rows=4, patients=5)
    summed = PoolingSetBackbone("sum").eval()
    square_root = PoolingSetBackbone("sqrt").eval()
    mean = PoolingSetBackbone("mean").eval()
    square_root.load_state_dict(summed.state_dict())
    mean.load_state_dict(summed.state_dict())

    total = summed.pooled_patients(summary, tokens, mask)
    root = square_root.pooled_patients(summary, tokens, mask)
    averaged = mean.pooled_patients(summary, tokens, mask)
    count = mask.sum(1).clamp_min(1).to(total.dtype).unsqueeze(-1)
    assert torch.allclose(total, root * count.sqrt(), atol=1e-6, rtol=1e-6)
    assert torch.allclose(total, averaged * count, atol=1e-6, rtol=1e-6)


def test_pooling_set_models_are_parameter_matched():
    counts = {
        parameter_count(build_pooling_set_qr_model(pooling))
        for pooling in ("sum", "sqrt", "mean")
    }
    assert counts == {8_641}


def test_pooling_set_information_ladder_is_parameter_matched_and_registered():
    models = {
        level: PoolingSetBackbone("mean", information=level).eval()
        for level in ("L0", "L1", "L2", "L3")
    }
    baseline = models["L3"].state_dict()
    for model in models.values():
        assert {
            name: tuple(value.shape) for name, value in model.state_dict().items()
        } == {name: tuple(value.shape) for name, value in baseline.items()}
        model.load_state_dict(baseline)

    summary, tokens, mask = _batch()
    changed = summary.clone()
    changed[:, 3:] += 1000.0
    assert torch.equal(models["L0"](summary), models["L0"](changed))

    changed_l1 = summary.clone()
    changed_l1[:, 4:] += 1000.0
    assert torch.equal(models["L1"](summary), models["L1"](changed_l1))
    assert not torch.equal(models["L1"](summary), models["L1"](changed))
    assert not torch.equal(models["L2"](summary), models["L2"](changed_l1))

    changed_tokens = tokens + 1000.0
    changed_aggregates = summary.clone()
    changed_aggregates[:, 3:] += 1000.0
    expected_l3 = models["L3"](summary, tokens, mask)
    assert torch.equal(expected_l3, models["L3"](changed_aggregates, tokens, mask))
    assert not torch.equal(expected_l3, models["L3"](summary, changed_tokens, mask))


def test_pooling_set_pto_uses_exact_selected_backbone():
    model = build_pooling_set_pto_model(
        "mean", "normal", 1e-4, initial_location=2.0, initial_sigma=0.5
    )
    assert isinstance(model.backbone, PoolingSetBackbone)
    assert model.backbone.pooling == "mean" and model.backbone.information == "L3"
    assert parameter_count(model) == 8_642


def test_flat_pto_outputs_constraints_and_registered_loss():
    summary, tokens, mask = _batch(rows=4, patients=5)
    tokens = tokens.sigmoid()
    model = FlatPTO(1e-4, initial_new_location=1.5, initial_new_sigma=0.75)
    with torch.no_grad():
        for layer in model.new_demand_encoder:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.fill_(0.1)
                layer.bias.fill_(1.0)
        model.new_location_head.weight.fill_(0.1)
        model.new_location_head.bias.zero_()
    positive_logits, amount, new_location = model(summary, tokens, mask)
    changed_summary = summary + 1_000.0
    changed_logits, changed_amount, changed_new_location = model(changed_summary, tokens, mask)
    raw_u = 0.5 + 5.5 * tokens[..., 0]
    assert model.INPUT_SPEC == "patient_only_a_v2"
    assert model.PATIENT_INPUTS == ("u", "r", "s")
    assert model.NEW_DEMAND_INPUTS == ("c", "I", "N_minus")
    assert model.patient_encoder[0].in_features == 3
    assert parameter_count(model) == 2_468
    assert torch.equal(positive_logits, changed_logits)
    assert torch.equal(amount, changed_amount)
    assert not torch.equal(new_location, changed_new_location)
    assert positive_logits.shape == amount.shape == mask.shape
    assert new_location.shape == (len(summary),)
    assert torch.all(amount >= 0.0)
    assert torch.all(amount[mask] <= raw_u[mask])
    assert torch.all(amount[~mask] == 0.0)

    allocations = torch.zeros_like(amount)
    allocations[mask] = 0.4 * raw_u[mask]
    demand_plus = torch.linspace(0.0, 3.0, len(summary))
    components = flat_pto_loss(
        model,
        positive_logits,
        amount,
        new_location,
        allocations,
        tokens,
        mask,
        demand_plus,
        return_components=True,
    )
    assert set(components) == {
        "total",
        "positive_bce",
        "amount_mse",
        "new_demand_nll",
    }
    assert torch.allclose(
        components["total"],
        components["positive_bce"]
        + components["amount_mse"]
        + components["new_demand_nll"],
    )
    components["total"].backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize("kind", ("set", "dat"))
def test_padding_values_are_fully_masked(kind):
    summary, tokens, mask = _batch()
    changed = tokens.clone()
    changed[~mask] = 1e6
    model = build_backbone(kind).eval()
    assert torch.allclose(
        model(summary, tokens, mask),
        model(summary, changed, mask),
        atol=1e-6,
        rtol=1e-6,
    )


def test_information_levels_gate_summaries_and_drop_tokens():
    assert information_controls("L0").summary_gate == (True, True, False, False, False, False)
    assert information_controls("L1").summary_gate == (True, True, True, True, False, False)
    assert information_controls("L2").drop_tokens
    assert not information_controls("L3").drop_tokens

    summary, tokens, mask = _batch()
    changed_summary = summary.clone()
    changed_summary[:, 2:] += 1000
    l0 = build_backbone("nn", information="L0").eval()
    assert torch.equal(l0(summary), l0(changed_summary))

    changed_tokens = tokens + 1000
    for kind in ("set", "dat"):
        l2 = build_backbone(kind, information="L2").eval()
        assert torch.equal(l2(summary, tokens, mask), l2(summary, changed_tokens, ~mask))


def test_no_sa_and_no_state_patient_remove_the_intended_paths():
    summary, tokens, mask = _batch()
    no_sa = DATBackbone(variant="no_sa").eval()
    expected = no_sa(summary, tokens, mask)
    with torch.no_grad():
        for parameter in no_sa.self_attention.parameters():
            parameter.fill_(123.0)
        for parameter in no_sa.sa_norm.parameters():
            parameter.fill_(-321.0)
    assert torch.equal(expected, no_sa(summary, tokens, mask))

    no_state = DATBackbone(variant="no_state_patient").eval()
    changed_summary = summary + torch.randn_like(summary) * 100
    assert torch.allclose(
        no_state.patient_context(summary, tokens, mask),
        no_state.patient_context(changed_summary, tokens, mask),
        atol=1e-6,
        rtol=1e-6,
    )


def test_mean_and_sum_pool_have_registered_cardinality_behavior():
    summary = torch.zeros(2, 6)
    one = torch.tensor([[[1.0, -0.5, 0.25]], [[-1.0, 0.5, -0.25]]])
    two = one.repeat(1, 2, 1)
    one_mask = torch.ones(2, 1, dtype=torch.bool)
    two_mask = torch.ones(2, 2, dtype=torch.bool)
    mean = DATBackbone(variant="mean_pool").eval()
    summed = DATBackbone(variant="sum_pool").eval()
    summed.load_state_dict(mean.state_dict())
    assert torch.allclose(
        mean.patient_context(summary, one, one_mask),
        mean.patient_context(summary, two, two_mask),
        atol=1e-6,
        rtol=1e-6,
    )
    assert not torch.allclose(
        summed.patient_context(summary, one, one_mask),
        summed.patient_context(summary, two, two_mask),
    )


def test_normal_pto_nll_and_quantiles_use_raw_demand():
    summary = torch.zeros(3, 6)
    model = build_pto_model(
        "nn",
        "normal",
        1e-4,
        initial_location=2.0,
        initial_sigma=0.5,
    )
    location = model(summary, None, None)
    target = torch.full((3,), 2.0)
    expected = math.log(0.5) + 0.5 * math.log(2 * math.pi)
    assert pto_nll(model, location, target).item() == pytest.approx(expected)
    quantiles = pto_quantile(model, location, [0.5, 0.9])
    assert quantiles.shape == (3, 2)
    assert torch.allclose(quantiles[:, 0], target, atol=1e-6)
    assert torch.all(quantiles[:, 1] > quantiles[:, 0])


def test_lognormal_pto_uses_log1p_jacobian_and_backtransform():
    summary = torch.zeros(3, 6)
    target = torch.full((3,), 2.0)
    transformed = math.log1p(2.0)
    model = build_pto_model(
        "nn",
        "lognormal",
        1e-4,
        initial_location=transformed,
        initial_sigma=0.5,
    )
    location = model(summary, None, None)
    expected = math.log(0.5) + 0.5 * math.log(2 * math.pi) + transformed
    assert pto_nll(model, location, target).item() == pytest.approx(expected)
    quantiles = pto_quantile(model, location, [0.5, 0.9])
    assert torch.allclose(quantiles[:, 0], target, atol=1e-6)
    assert torch.all(quantiles[:, 1] > quantiles[:, 0])
    with pytest.raises(ValueError, match="nonnegative"):
        pto_nll(model, location, -target)


def test_empty_token_axis_is_supported_without_attention_nans():
    summary = torch.randn(3, 6)
    tokens = torch.empty(3, 0, 3)
    mask = torch.empty(3, 0, dtype=torch.bool)
    for model in (SetBackbone(), DATBackbone()):
        output = model(summary, tokens, mask)
        assert output.shape == (3, 32)
        assert torch.isfinite(output).all()


def test_qr_and_pto_forward_share_the_runner_signature():
    summary, tokens, mask = _batch(rows=3)
    qr = build_qr_model("dat", variant="full", information="L3")
    pto = build_pto_model("dat", "normal", 1e-4, variant="full", information="L3")
    assert qr(summary, tokens, mask).shape == (3,)
    assert pto(summary, tokens, mask).shape == (3,)
