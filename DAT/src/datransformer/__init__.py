"""DAT public model interface."""

from .model import DecisionAwareTransformer, build_model
from .trainer import fit_transfer_predict
from .transfer import inject_lora, load_adapter, load_adapter_payload, load_pretrained_checkpoint, save_adapter

__all__ = [
    "DecisionAwareTransformer",
    "build_model",
    "fit_transfer_predict",
    "inject_lora",
    "load_adapter",
    "load_adapter_payload",
    "load_pretrained_checkpoint",
    "save_adapter",
]
