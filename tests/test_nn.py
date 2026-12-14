import unittest

import numpy as np
from scipy.stats import norm

from beamcrack.mdn import init_mdn, mdn_nll_and_grad
from beamcrack.metrics import (
    mixture_nll,
    mixture_point_estimate,
    mixture_quantiles,
    symmetry_aware_position_error,
)
from beamcrack.mlp import init_mlp, mse_loss_and_grad


class TestNeuralNetworkGradients(unittest.TestCase):
    def test_mlp_gradient(self) -> None:
        rng = np.random.default_rng(0)
        inputs = rng.standard_normal((6, 3))
        targets = rng.standard_normal((6, 2))
        model = init_mlp(3, (5,), 2, seed=1)
        _, parameters, gradients, _ = mse_loss_and_grad(model, inputs, targets)
        epsilon = 1e-6
        for parameter, gradient in zip(parameters, gradients):
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + epsilon
                plus = mse_loss_and_grad(model, inputs, targets)[0]
                parameter[index] = original - epsilon
                minus = mse_loss_and_grad(model, inputs, targets)[0]
                parameter[index] = original
                numeric = (plus - minus) / (2 * epsilon)
                self.assertAlmostEqual(float(gradient[index]), numeric, places=5)

    def test_mdn_gradient(self) -> None:
        rng = np.random.default_rng(1)
        inputs = rng.standard_normal((5, 3))
        targets = rng.standard_normal((5, 2))
        model = init_mdn(3, (4,), n_components=2, seed=2)
        _, parameters, gradients = mdn_nll_and_grad(model, inputs, targets)
        epsilon = 1e-6
        for parameter, gradient in zip(parameters, gradients):
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + epsilon
                plus = mdn_nll_and_grad(model, inputs, targets)[0]
                parameter[index] = original - epsilon
                minus = mdn_nll_and_grad(model, inputs, targets)[0]
                parameter[index] = original
                numeric = (plus - minus) / (2 * epsilon)
                self.assertAlmostEqual(float(gradient[index]), numeric, places=5)


class TestMixtureMetrics(unittest.TestCase):
    def test_single_gaussian_quantiles(self) -> None:
        weights = np.ones((1, 1))
        means = np.zeros((1, 1, 1))
        stds = np.ones((1, 1, 1))
        lower, upper = mixture_quantiles(weights, means, stds, (0.05, 0.95))
        self.assertAlmostEqual(float(lower[0][0]), norm.ppf(0.05), places=6)
        self.assertAlmostEqual(float(upper[0][0]), norm.ppf(0.95), places=6)

    def test_mixture_nll_and_point_estimate(self) -> None:
        weights = np.array([[0.25, 0.75]])
        means = np.array([[[0.0, 0.0], [1.0, 1.0]]])
        stds = np.ones((1, 2, 2))
        target = np.array([[1.0, 1.0]])
        log_probability = np.log(
            0.25 * norm.pdf(1.0) ** 2 + 0.75 * norm.pdf(0.0) ** 2
        )
        self.assertAlmostEqual(
            mixture_nll(weights, means, stds, target), float(-log_probability), places=10
        )
        np.testing.assert_allclose(
            mixture_point_estimate(weights, means), np.array([[1.0, 1.0]])
        )

    def test_symmetry_aware_error(self) -> None:
        error = symmetry_aware_position_error(
            np.array([0.2, 0.5]), np.array([0.8, 0.5])
        )
        np.testing.assert_allclose(error, [0.0, 0.0], atol=1e-15)


if __name__ == "__main__":
    unittest.main()
