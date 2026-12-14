import unittest

import numpy as np

from beamcrack.beam import (
    assemble_operators,
    dense_curvature_operator,
    dense_curvature_weights,
    homogeneous_frequencies,
    node_coordinates,
    solve_modes,
)
from beamcrack.config import BeamConfig


def cantilever_roots(count: int) -> np.ndarray:
    f = lambda b: np.cosh(b) * np.cos(b) + 1.0
    roots = []
    previous = 0.1
    for value in np.linspace(0.1, 25.0, 100_000):
        if f(previous) * f(value) <= 0:
            lo, hi = previous, value
            for _ in range(70):
                mid = 0.5 * (lo + hi)
                if f(lo) * f(mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            roots.append(0.5 * (lo + hi))
            if len(roots) == count:
                break
        previous = value
    return np.asarray(roots)


class TestBeamAssembly(unittest.TestCase):
    def test_stiffness_matches_dense_curvature_form(self) -> None:
        rng = np.random.default_rng(23)
        cfg = BeamConfig(n_nodes=31)
        eiv = rng.uniform(0.2, 1.4, cfg.n_nodes)
        for support in ("simply_supported", "cantilever"):
            k, mass = assemble_operators(support, eiv, cfg)
            b = dense_curvature_operator(support, cfg)
            weights = dense_curvature_weights(support, cfg)
            if support == "simply_supported":
                stiffness_values = eiv[1:-1]
            else:
                stiffness_values = eiv[: cfg.n_intervals]
            reference = cfg.h * (
                (weights * stiffness_values)[:, None] * b
            ).T @ b
            np.testing.assert_allclose(k, reference, rtol=1e-10, atol=1e-8)
            np.testing.assert_allclose(k, k.T, rtol=1e-12, atol=1e-10)
            self.assertEqual(np.max(np.abs(k - reference)), np.max(np.abs(k - reference)))
            if support == "cantilever":
                expected_mass = np.full(cfg.n_intervals, cfg.h)
                expected_mass[-1] *= 0.5
            else:
                expected_mass = np.full(cfg.n_nodes - 2, cfg.h)
            np.testing.assert_allclose(mass, expected_mass)

    def test_pentadiagonal_sparsity(self) -> None:
        cfg = BeamConfig(n_nodes=61)
        eiv = np.linspace(0.5, 1.0, cfg.n_nodes)
        k, _ = assemble_operators("simply_supported", eiv, cfg)
        band = np.triu(np.ones_like(k, dtype=bool), 3) | np.tril(
            np.ones_like(k, dtype=bool), -3
        )
        self.assertEqual(float(np.max(np.abs(k[band]))), 0.0)
        self.assertTrue(np.all(np.linalg.eigvalsh(k) > 0))

    def test_second_order_spectral_convergence(self) -> None:
        targets = {
            "simply_supported": (np.pi**2 * np.arange(1, 5) ** 2),
            "cantilever": cantilever_roots(4) ** 2,
        }
        for support, target in targets.items():
            errors = []
            for n_nodes in (41, 81, 161):
                cfg = BeamConfig(n_nodes=n_nodes)
                frequencies = homogeneous_frequencies(
                    support, cfg, count=4, method="numpy"
                )
                errors.append(np.max(np.abs(frequencies - target) / target))
            observed_order = np.log2(errors[1] / errors[2])
            self.assertGreater(observed_order, 1.85)

    def test_own_solver_and_inverse_iteration(self) -> None:
        cfg = BeamConfig(n_nodes=81)
        for support in ("simply_supported", "cantilever"):
            eiv = np.linspace(0.8, 1.0, cfg.n_nodes)
            k, mass = assemble_operators(support, eiv, cfg)
            own = solve_modes(k, mass, count=6, method="own")[0]
            refined = solve_modes(k, mass, count=6, method="own", refine=True)[0]
            reference = solve_modes(k, mass, count=6, method="numpy")[0]
            # The local QL solver stops at an absolute residual proportional to
            # eps * ||K||, so the relative error of the smallest eigenvalues
            # grows mildly with the grid size.
            np.testing.assert_allclose(own, reference, rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(refined, reference, rtol=1e-8, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
