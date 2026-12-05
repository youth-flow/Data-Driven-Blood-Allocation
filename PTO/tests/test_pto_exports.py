from pto import FAMILIES, FlatPTO, build_pto_nn, build_pto_set, fit_linear_pto


def test_pto_variants_and_families_are_public():
    assert FAMILIES == {"normal", "lognormal"}
    assert callable(fit_linear_pto)
    assert build_pto_nn(3, "normal", 1e-4).family == "normal"
    assert build_pto_set(3, 4, "lognormal", 1e-4).family == "lognormal"
    assert FlatPTO(3, 4, 1e-4).patient_dim == 4
