"""Reload complete DAT or LoRA artifacts without fitting to evaluation data."""

from pathlib import Path

import numpy as np
from dat_study.data import DailySets
from dat_study.runtime import device_for
from .model import build_model
from .trainer import predict
from .transfer import load_adapter_payload, load_pretrained_checkpoint


def predict_artifact(state, data, config):
    if "scalar_adapters" in state:
        if state.get("transfer_mode") != "lora":
            raise ValueError("DAT adapter artifact has an incompatible transfer mode")
        base = state.get("base_checkpoint")
        if not base or not Path(base).is_file():
            raise ValueError("DAT adapter artifact has no readable base checkpoint")
        result = []
        adapters = state["scalar_adapters"]
        if not isinstance(adapters, list) or not adapters:
            raise ValueError("DAT adapter artifact contains no scalar adapters")
        for fitted in adapters:
            tau = float(fitted["tau"])
            selected = fitted["config"]
            model = build_model(selected, state["metadata"]).to(device_for(selected))
            load_pretrained_checkpoint(model, base, tau=tau, strict=True)
            load_adapter_payload(fitted, model, strict=True)
            result.append(predict(model, "DAT", DailySets(data, "eval"), data, selected))
        return np.concatenate(result, axis=1)
    if "scalar_models" not in state:
        raise ValueError("DAT artifact contains neither scalar models nor LoRA adapters")
    result = []
    for fitted in state["scalar_models"]:
        selected = fitted["config"]
        model = build_model(selected, state["metadata"]).to(device_for(selected))
        model.load_state_dict(fitted["model_state"], strict=True)
        result.append(predict(model, "DAT", DailySets(data, "eval"), data, selected))
    return np.concatenate(result, axis=1)
