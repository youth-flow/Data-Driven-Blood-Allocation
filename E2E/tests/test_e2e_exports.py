from e2e import build_e2e_nn, build_e2e_set, fit_linear_e2e


def test_e2e_variants_are_public():
    assert callable(fit_linear_e2e)
    assert build_e2e_nn(3).backbone.input_dim == 3
    assert build_e2e_set(3, 4).backbone.patient_dim == 4
