from dat_study.experiments.real import (
    MODEL_METHODS,
    REPORT_METHODS,
    _method_seeds,
    load_config,
    prediction_path,
)


def test_real_protocol_has_exactly_ten_rows_and_32_predictions_per_split():
    config = load_config()

    assert REPORT_METHODS == (*MODEL_METHODS, "SAA", "Perfect")
    assert len(MODEL_METHODS) == 8
    assert len(REPORT_METHODS) == 10
    assert sum(len(_method_seeds(config, method)) for method in MODEL_METHODS) == 32
    assert config["models"]["pto_family"].lower() == "normal"
    assert config["wsaa"]["input"] == "aggregate23"
    assert (
        prediction_path(config, "test_2019", "E2E-L", None)
        .as_posix()
        .endswith("outputs/real/predictions/E2E-L/prediction.npy")
    )
    assert (
        prediction_path(config, "stress_2020", "E2E-L", None)
        .as_posix()
        .endswith("outputs/real/predictions/stress_2020/E2E-L/prediction.npy")
    )


def test_real_smoke_protocol_preserves_methods_but_uses_one_seed():
    config = load_config(smoke=True)

    assert len(REPORT_METHODS) == 10
    assert sum(len(_method_seeds(config, method)) for method in MODEL_METHODS) == 8
    assert config["training"]["steps"] == 2
