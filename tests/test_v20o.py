import numpy as np

from experiments.v20o_dqc_targets import discounted_sum_to_gamma_power


def test_discounted_unit_success_return_converts_to_gamma_power():
    gamma = 0.995
    discounted = np.asarray([
        1.0,
        1.0 + gamma,
        sum(gamma ** k for k in range(5)),
        1.0 / (1.0 - gamma),
    ], dtype=np.float32)
    valid = np.asarray([True, True, True, False])
    loss_mask = np.asarray([True, True, True, False])
    power, out_valid, out_loss = discounted_sum_to_gamma_power(discounted, gamma, valid, loss_mask)
    np.testing.assert_allclose(power[:3], [gamma, gamma ** 2, gamma ** 5], rtol=2e-5, atol=2e-6)
    assert power[3] == 0.0
    np.testing.assert_array_equal(out_valid, valid)
    np.testing.assert_array_equal(out_loss, loss_mask)
