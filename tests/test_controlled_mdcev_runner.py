from dat_study.controlled_mdcev_runner import (
    DAT_VARIANT_METHODS,
    P1_METHODS,
    _fit_linear_quantile_highs,
    load_config,
)


def test_registered_method_matrix_and_smoke_budget():
    config = load_config(smoke=True)

    assert len(P1_METHODS) == 11
    assert len(DAT_VARIANT_METHODS) == 8
    assert "Oracle" not in P1_METHODS
    assert config["training"]["steps"] == 16
    assert config["training"]["estimator_seeds"] == [20261130]


def test_lqr_uses_unpenalized_highs_ipm():
    import numpy as np

    rng = np.random.default_rng(71)
    x = rng.uniform(size=(300, 6))
    y = 2.0 + x @ np.array([0.3, -0.4, 0.8, 0.0, 0.2, 0.5]) + rng.normal(scale=0.4, size=len(x))
    tau = 0.9

    fitted, solver = _fit_linear_quantile_highs(x, y, x, tau)

    assert fitted.shape == y.shape
    assert solver.solver == "highs-ipm"
    assert solver.alpha == 0.0
