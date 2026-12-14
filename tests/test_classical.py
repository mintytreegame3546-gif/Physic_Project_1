import unittest

import numpy as np

from beamcrack.beam import cracked_modes
from beamcrack.classical import (
    FullModelInverse,
    KNNRegressor,
    PerturbationInverse,
    default_initial_points,
)
from beamcrack.config import BeamConfig
from beamcrack.perturbation import build_perturbation_model


class TestClassicalInverse(unittest.TestCase):
    def test_knn_interpolates_training_point(self) -> None:
        rng = np.random.default_rng(0)
        inputs = rng.normal(size=(80, 4))
        targets = rng.normal(size=(80, 2))
        model = KNNRegressor(k=1).fit(inputs, targets)
        prediction = model.predict(inputs[:5])
        np.testing.assert_allclose(prediction, targets[:5], atol=1e-12)

    def test_perturbation_gauss_newton(self) -> None:
        cfg = BeamConfig(n_nodes=81, k_modes=4)
        x_true, d_true = 0.3, 0.2
        model = build_perturbation_model("cantilever", cfg, count=4)
        frequencies = cracked_modes("cantilever", x_true, d_true, cfg, count=4)
        observed = frequencies / model.frequencies - 1.0
        inverse = PerturbationInverse(model, cfg, mode_count=4)
        fit = inverse.fit(observed, default_initial_points(cfg))
        self.assertLess(fit["cost"], 1e-6)
        self.assertAlmostEqual(fit["parameters"][1], d_true, delta=0.1)
        self.assertTrue(0.05 <= fit["parameters"][0] <= 0.95)

    def test_full_model_gauss_newton(self) -> None:
        cfg = BeamConfig(n_nodes=61, k_modes=4)
        x_true, d_true = 0.3, 0.35
        baseline = cracked_modes("cantilever", x_true, 0.0, cfg, count=4)
        frequencies = cracked_modes("cantilever", x_true, d_true, cfg, count=4)
        observed = frequencies / baseline - 1.0
        inverse = FullModelInverse("cantilever", cfg, mode_count=4)
        starts = [np.array([0.5, 0.3]), np.array([0.15, 0.2])]
        fit = inverse.fit(
            observed, starts, finite_difference_steps=np.array([1e-5, 1e-5])
        )
        self.assertLess(fit["cost"], 1e-10)
        np.testing.assert_allclose(fit["parameters"], [x_true, d_true], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
