from __future__ import annotations

import json

import pytest
import torch

import dat_study.real_deepsets_nested_information as nested
from dat_study.real_deepsets_models import build_qr_model, parameter_count


def _patients():
    torch.manual_seed(19)
    tokens = torch.randn(3, 5, 17)
    mask = torch.tensor(
        [[True, True, True, False, False], [True, False, False, False, False], [True] * 5]
    )
    return tokens, mask


def test_all_levels_use_the_literal_formal_e2e_set_capacity():
    for _level in nested.LEVELS:
        model = build_qr_model("set", information="L3", initial_quantile=32.0)
        assert parameter_count(model) == 9473


def test_patient_visibility_is_strictly_nested():
    tokens, mask = _patients()
    l0_tokens, l0_mask = nested.masked_patient_inputs(tokens, mask, "L0")
    l1_tokens, l1_mask = nested.masked_patient_inputs(tokens, mask, "L1")
    l2_tokens, l2_mask = nested.masked_patient_inputs(tokens, mask, "L2")
    l3_tokens, l3_mask = nested.masked_patient_inputs(tokens, mask, "L3")
    assert torch.equal(l0_tokens, torch.zeros_like(tokens))
    assert not bool(l0_mask.any())
    assert torch.equal(l1_tokens[..., :3], tokens[..., :3])
    assert torch.equal(l1_tokens[..., 3:], torch.zeros_like(tokens[..., 3:]))
    assert torch.equal(l2_tokens[..., :7], tokens[..., :7])
    assert torch.equal(l2_tokens[..., 7:], torch.zeros_like(tokens[..., 7:]))
    assert l1_mask is mask and l2_mask is mask
    assert l3_tokens is tokens and l3_mask is mask


def test_l3_is_permutation_invariant_under_the_formal_model():
    tokens, mask = _patients()
    torch.manual_seed(27)
    model = build_qr_model("set", information="L3")
    day = torch.randn(3, 15)
    permutation = torch.tensor([2, 0, 4, 1, 3])
    original = model(day, tokens, mask, None)
    permuted = model(day, tokens[:, permutation], mask[:, permutation], None)
    assert torch.allclose(original, permuted, atol=1e-6)


def test_config_and_status_are_isolated_and_json_serializable():
    config = nested.load_config()
    assert config["output_root"].endswith("real_deepsets_nested_information_v1")
    assert config["exact_baseline_root"].endswith("real_deepsets_final_v1")
    assert config["architecture"]["parameter_count"] == 9473
    assert config["training"]["steps"] == 800
    assert config["training"]["estimator_seeds"] == [
        20261130,
        20261131,
        20261132,
        20261133,
        20261134,
    ]
    result = nested.status(config)
    assert result["predictions"]["expected"] == 20
    assert isinstance(result["predictions"]["valid"], int)
    json.dumps(result, allow_nan=False)


def test_masking_rejects_invalid_contracts():
    tokens, mask = _patients()
    with pytest.raises(ValueError):
        nested.masked_patient_inputs(tokens[..., :16], mask, "L3")
    with pytest.raises(ValueError):
        nested.masked_patient_inputs(tokens, mask[:, :4], "L3")
    with pytest.raises(ValueError):
        nested.masked_patient_inputs(tokens, mask, "L4")
