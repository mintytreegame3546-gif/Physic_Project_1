import unittest

import numpy as np

from beamcrack.beam import cracked_modes
from beamcrack.config import BeamConfig
from beamcrack.perturbation import (
    build_perturbation_model,
    simpson_integral,
    simpson_weights,
)


class TestPerturbation(unittest.TestCase):
    def test_simpson_integrates_cubic_exactly(self) -> None:
        x = np.linspace(0.0, 2.0, 21)
        values = 1.0 + 2.0 * x + 3.0 * x**2 - 0.5 * x**3
        h = x[1] - x[0]
        numerical = simpson_integral(values, h)
        exact = 2.0 + 4.0 + 8.0 - 0.5 * 4.0
        self.assertAlmostEqual(float(numerical), exact, places=12)
        np.testing.assert_allclose(
            simpson_weights(20, h),
            np.array([1.0] + [4.0, 2.0] * 9 + [4.0, 1.0]) * h / 3.0,
        )

    def test_first_order_shift_agrees_with_full_solver(self) -> None:
        cfg = BeamConfig(n_nodes=201)
        for support in ("simply_supported", "cantilever"):
            model = build_perturbation_model(support, cfg, count=6)
            for x_crack in (0.2, 0.5):
                full = cracked_modes(support, x_crack, 0.05, cfg, count=6)
                actual = full / model.frequencies - 1.0
                predicted = model.relative_shifts(x_crack, 0.05)
                np.testing.assert_allclose(predicted, actual, atol=1.0e-4)
                self.assertLess(float(np.max(np.abs(actual))), 0.01)

    def test_perturbation_error_is_second_order_in_d(self) -> None:
        cfg = BeamConfig(n_nodes=201)
        for support in ("simply_supported", "cantilever"):
            model = build_perturbation_model(support, cfg, count=4)
            errors = []
            for d in (0.01, 0.02, 0.04):
                actual = cracked_modes(support, 0.3, d, cfg, count=4) / model.frequencies - 1.0
                predicted = model.relative_shifts(0.3, d)
                errors.append(float(np.max(np.abs(actual - predicted))))
            ratio = errors[2] / errors[1]
            self.assertGreater(ratio, 3.2)
            self.assertLess(ratio, 4.8)

    def test_gaussian_derivative(self) -> None:
        cfg = BeamConfig(n_nodes=201)
        model = build_perturbation_model("cantilever", cfg, count=3)
        shift, jacobian = model.relative_shifts_and_jacobian(0.4, 0.2)
        eps = 1e-6
        numeric_x = (
            model.relative_shifts(0.4 + eps, 0.2) - model.relative_shifts(0.4 - eps, 0.2)
        ) / (2 * eps)
        numeric_d = (
            model.relative_shifts(0.4, 0.2 + eps) - model.relative_shifts(0.4, 0.2 - eps)
        ) / (2 * eps)
        np.testing.assert_allclose(jacobian[:, 0], numeric_x, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(jacobian[:, 1], numeric_d, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(shift, model.relative_shifts(0.4, 0.2))


if __name__ == "__main__":
    unittest.main()
