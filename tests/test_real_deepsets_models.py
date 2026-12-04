import itertools

import pytest
import torch

from dat_study.real_deepsets_models import (
    AGGREGATE_DIM,
    DAY_DIM,
    FlatPTO,
    PATIENT_DIM,
    TABULAR_DIM,
    build_pto_model,
    build_qr_model,
    flat_pto_components,
    flat_pto_loss,
    parameter_count,
    pinball_loss,
    pto_nll,
    pto_quantile,
)


def _inputs(batch=4, patients=6):
    generator = torch.Generator().manual_seed(7)
    tabular = torch.randn(batch, TABULAR_DIM, generator=generator)
    day = torch.randn(batch, DAY_DIM, generator=generator)
    tokens = torch.randn(batch, patients, PATIENT_DIM, generator=generator)
    mask = torch.ones(batch, patients, dtype=torch.bool)
    mask[0, -2:] = False
    aggregate = torch.randn(batch, AGGREGATE_DIM, generator=generator)
    return tabular, day, tokens, mask, aggregate


def test_frozen_parameter_counts():
    assert parameter_count(build_qr_model("nn")) == 1_857
    assert parameter_count(build_qr_model("set")) == 9_473
    assert parameter_count(build_pto_model("nn", "normal", 1e-4)) == 1_858
    assert parameter_count(build_pto_model("set", "normal", 1e-4)) == 9_474


def test_e2e_model_shapes_and_initialized_head():
    tabular, day, tokens, mask, aggregate = _inputs()
    nn_model = build_qr_model("nn", initial_quantile=12.5)
    set_model = build_qr_model("set", initial_quantile=12.5)
    assert torch.allclose(nn_model(tabular), torch.full((4,), 12.5))
    assert torch.allclose(set_model(day, tokens, mask, aggregate), torch.full((4,), 12.5))


def test_set_model_is_permutation_invariant():
    _, day, tokens, mask, aggregate = _inputs()
    model = build_qr_model("set")
    permutation = torch.tensor([4, 1, 5, 0, 3, 2])
    original = model(day, tokens, mask, aggregate)
    permuted = model(day, tokens[:, permutation], mask[:, permutation], aggregate)
    torch.testing.assert_close(original, permuted)


def test_masked_tokens_do_not_change_prediction():
    _, day, tokens, mask, aggregate = _inputs()
    model = build_qr_model("set")
    changed = tokens.clone()
    changed[~mask] = 1_000_000.0
    torch.testing.assert_close(
        model(day, tokens, mask, aggregate),
        model(day, changed, mask, aggregate),
    )


def test_empty_patient_sets_are_finite():
    _, day, tokens, mask, aggregate = _inputs()
    mask.zero_()
    prediction = build_qr_model("set")(day, tokens, mask, aggregate)
    assert prediction.shape == (4,)
    assert torch.isfinite(prediction).all()


def test_information_levels_have_equal_parameter_counts():
    counts = [parameter_count(build_qr_model("set", information=level)) for level in ("L0", "L1", "L2", "L3")]
    assert counts == [9_473] * 4


def test_information_interventions_use_only_registered_context():
    _, day, tokens, mask, aggregate = _inputs()
    changed_tokens = tokens + 100.0
    changed_clinical = aggregate.clone()
    changed_clinical[:, :4] += 100.0
    changed_volume = aggregate.clone()
    changed_volume[:, 4:] += 100.0

    l0 = build_qr_model("set", information="L0")
    torch.testing.assert_close(
        l0(day, tokens, mask, aggregate),
        l0(day, changed_tokens, ~mask, changed_volume),
    )

    l1 = build_qr_model("set", information="L1")
    torch.testing.assert_close(
        l1(day, tokens, mask, aggregate),
        l1(day, changed_tokens, ~mask, changed_clinical),
    )
    assert not torch.allclose(
        l1(day, tokens, mask, aggregate),
        l1(day, changed_tokens, ~mask, changed_volume),
    )

    l2 = build_qr_model("set", information="L2")
    assert not torch.allclose(
        l2(day, tokens, mask, aggregate),
        l2(day, changed_tokens, ~mask, changed_clinical),
    )

    l3 = build_qr_model("set", information="L3")
    torch.testing.assert_close(
        l3(day, tokens, mask, aggregate),
        l3(day, tokens, mask, changed_volume),
    )


@pytest.mark.parametrize("kind,family", list(itertools.product(("nn", "set"), ("normal", "lognormal"))))
def test_pto_nll_and_quantile(kind, family):
    tabular, day, tokens, mask, aggregate = _inputs()
    model = build_pto_model(
        kind,
        family,
        1e-4,
        initial_location=1.0,
        initial_sigma=0.5,
    )
    location = model(tabular) if kind == "nn" else model(day, tokens, mask, aggregate)
    target = torch.arange(1, 5, dtype=torch.float32)
    loss = pto_nll(model, location, target)
    quantile = pto_quantile(model, location, 0.9)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert quantile.shape == (4, 1) and torch.isfinite(quantile).all()


def test_pinball_matches_manual_value():
    prediction = torch.tensor([1.0, 3.0])
    target = torch.tensor([2.0, 1.0])
    expected = torch.tensor((0.9 * 1.0 + 0.1 * 2.0) / 2.0)
    torch.testing.assert_close(pinball_loss(prediction, target, 0.9), expected)


def test_invalid_shapes_and_model_names_fail_fast():
    tabular, day, tokens, mask, aggregate = _inputs()
    with pytest.raises(ValueError, match="tabular"):
        build_qr_model("nn")(tabular[:, :-1])
    with pytest.raises(ValueError, match="tokens"):
        build_qr_model("set")(day, tokens[:, :, :-1], mask, aggregate)
    with pytest.raises(ValueError, match="kind"):
        build_qr_model("dat")
    with pytest.raises(ValueError, match="family"):
        build_pto_model("nn", "gamma", 1e-4)


def test_flat_pto_shapes_support_and_parameter_count():
    _, day, tokens, mask, _ = _inputs()
    model = FlatPTO(1e-4, initial_new_location=2.0, initial_new_sigma=0.75)
    logits, log_amount, new_location = model(day, tokens, mask)
    assert parameter_count(model) == 3_780
    assert logits.shape == log_amount.shape == mask.shape
    assert new_location.shape == (len(day),)
    assert bool((log_amount >= 0).all())
    assert torch.isfinite(logits).all() and torch.isfinite(log_amount).all()
    assert torch.all(logits[~mask] == 0) and torch.all(log_amount[~mask] == 0)
    torch.testing.assert_close(new_location, torch.full_like(new_location, 2.0))


def test_flat_pto_loss_is_finite_and_has_registered_components():
    _, day, tokens, mask, _ = _inputs()
    model = FlatPTO(1e-4, initial_new_sigma=1.5)
    logits, log_amount, location = model(day, tokens, mask)
    patient_demand = torch.zeros_like(logits)
    patient_demand[mask] = torch.linspace(0.0, 6.0, int(mask.sum()))
    new_demand = torch.arange(1, len(day) + 1, dtype=day.dtype)
    pieces = flat_pto_loss(
        model,
        logits,
        log_amount,
        location,
        patient_demand,
        mask,
        new_demand,
        return_components=True,
    )
    assert set(pieces) == {"total", "positive_bce", "amount_log1p_mse", "new_demand_nll"}
    assert all(value.ndim == 0 and torch.isfinite(value) for value in pieces.values())
    torch.testing.assert_close(
        pieces["total"],
        pieces["positive_bce"] + pieces["amount_log1p_mse"] + pieces["new_demand_nll"],
    )


def test_flat_pto_all_zero_and_empty_patient_edges_are_finite():
    _, day, tokens, mask, _ = _inputs()
    mask.zero_()
    model = FlatPTO(1e-4)
    logits, log_amount, location = model(day, tokens, mask)
    pieces = flat_pto_loss(
        model,
        logits,
        log_amount,
        location,
        torch.zeros_like(logits),
        mask,
        torch.zeros(len(day)),
        return_components=True,
    )
    assert pieces["positive_bce"] == 0
    assert pieces["amount_log1p_mse"] == 0
    assert torch.isfinite(pieces["total"])


def test_flat_pto_components_are_convolution_ready_and_uncapped():
    _, day, tokens, mask, _ = _inputs()
    model = FlatPTO(1e-4, initial_new_sigma=0.4)
    with torch.no_grad():
        model.positive_head.bias.fill_(2.0)
        model.log_amount_head.weight.zero_()
        model.log_amount_head.bias.fill_(4.0)
    logits, log_amount, location = model(day, tokens, mask)
    probability, amount, new_location, scale = flat_pto_components(
        model, logits, log_amount, location, mask
    )
    assert probability.shape == amount.shape == mask.shape
    assert new_location.shape == scale.shape == (len(day),)
    assert bool(((probability[mask] > 0) & (probability[mask] < 1)).all())
    assert bool((amount[mask] > 20).all())  # deliberately no Y <= application cap
    assert torch.all(probability[~mask] == 0) and torch.all(amount[~mask] == 0)
    torch.testing.assert_close(scale, torch.full_like(scale, 0.4))
