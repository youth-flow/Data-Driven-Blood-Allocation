"""Load only the requested model. Sibling model packages are never imported."""

from importlib import import_module
from pathlib import Path
import sys

PACKAGES = {
    "DAT": "datransformer",
    "SAA": "saa_experiment",
    "wSAA": "wsaa_experiment",
    "Set-ETO": "set_eto",
    "Set-PTO": "set_eto",
    "LQR": "lqr_experiment",
    "GBQR": "gbqr_experiment",
    "DeepQR": "deep_qr",
    "Set-QR": "set_qr",
    "NB": "nb_experiment",
    "PTO": "nb_experiment",
    "Deep-PTO": "nb_experiment",
    "L-PTO": "l_pto",
    "GB-PTO": "gb_pto",
}

MODEL_PATHS = {
    "DAT": "DAT",
    "SAA": "SAA/SAA",
    "wSAA": "SAA/wSAA",
    "Set-ETO": "ETO/Set-ETO",
    "Set-PTO": "ETO/Set-ETO",
    "LQR": "QR/LQR",
    "GBQR": "QR/GBQR",
    "DeepQR": "QR/DeepQR",
    "Set-QR": "QR/SetQR",
    "NB": "QR/NB",
    "PTO": "QR/NB",
    "Deep-PTO": "QR/NB",
    "L-PTO": "PTO/L-PTO",
    "GB-PTO": "PTO/GB-PTO",
}


def backend(method, operation):
    if method not in PACKAGES:
        raise ValueError("Unknown method")
    folder = MODEL_PATHS[method]
    source = Path(__file__).resolve().parents[2] / folder / "src"
    if source.is_dir() and str(source) not in sys.path:
        sys.path.insert(0, str(source))
    module = "trainer" if method.startswith("DAT") and operation == "training" else operation
    return import_module(f"{PACKAGES[method]}.{module}")
