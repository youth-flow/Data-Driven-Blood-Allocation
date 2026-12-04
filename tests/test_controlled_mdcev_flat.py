import numpy as np

from dat_study.controlled_mdcev_flat import flat_convolution_quantile


def test_flat_convolution_respects_degenerate_patient_shift():
    probabilities = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    amounts = np.array([[2.5, 9.0], [2.5, 9.0]], dtype=np.float32)
    location = np.array([3.0, 3.0], dtype=np.float32)
    scale = np.array([1.2, 1.2], dtype=np.float32)

    shifted, diagnostics = flat_convolution_quantile(
        probabilities,
        amounts,
        location,
        scale,
        draws=4096,
        seed=7,
        batch_size=1,
        device="cpu",
    )
    normal_only, _ = flat_convolution_quantile(
        np.zeros_like(probabilities),
        np.zeros_like(amounts),
        location,
        scale,
        draws=4096,
        seed=7,
        batch_size=2,
        device="cpu",
    )

    np.testing.assert_allclose(shifted - normal_only, 2.5, rtol=0.0, atol=2e-6)
    np.testing.assert_array_equal(shifted[0], shifted[1])
    assert diagnostics["quantile_convention"] == "higher"


def test_flat_convolution_is_reproducible_and_validates_power_of_two():
    p = np.full((3, 2), 0.4, dtype=np.float32)
    amount = np.ones((3, 2), dtype=np.float32)
    location = np.zeros(3, dtype=np.float32)
    scale = np.ones(3, dtype=np.float32)
    first, _ = flat_convolution_quantile(
        p, amount, location, scale, draws=1024, seed=19, device="cpu"
    )
    second, _ = flat_convolution_quantile(
        p, amount, location, scale, draws=1024, seed=19, device="cpu"
    )
    np.testing.assert_array_equal(first, second)

    import pytest

    with pytest.raises(ValueError, match="power of two"):
        flat_convolution_quantile(
            p, amount, location, scale, draws=1000, seed=19, device="cpu"
        )
