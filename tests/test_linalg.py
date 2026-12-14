import unittest

import numpy as np
from scipy.linalg import eigvalsh

from beamcrack.linalg import (
    generalized_diag_eigh,
    inverse_power,
    lu_factor,
    lu_solve,
    symmetric_qr_eigh,
)


class TestLinearAlgebra(unittest.TestCase):
    def test_householder_qr_matches_library(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.standard_normal((60, 60))
        a = 0.5 * (a + a.T)
        values, vectors = symmetric_qr_eigh(a)
        reference = eigvalsh(a)
        np.testing.assert_allclose(values, reference, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a @ vectors, vectors * values, atol=1e-10)
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(60), atol=1e-10)

    def test_lu_with_partial_pivoting(self) -> None:
        rng = np.random.default_rng(11)
        a = rng.standard_normal((40, 40))
        b = rng.standard_normal(40)
        solution = lu_solve(lu_factor(a), b)
        np.testing.assert_allclose(a @ solution, b, rtol=1e-12, atol=1e-11)

    def test_inverse_power_refines_smallest_eigenpair(self) -> None:
        rng = np.random.default_rng(13)
        q, _ = np.linalg.qr(rng.standard_normal((30, 30)))
        values = np.linspace(1.0, 5.0, 30)
        a = q @ np.diag(values) @ q.T
        value, vector, _ = inverse_power(a, 0.98, initial_vector=np.ones(30))
        self.assertAlmostEqual(value, 1.0, places=9)
        rq = float(vector @ a @ vector)
        self.assertAlmostEqual(rq, 1.0, places=8)

    def test_generalized_diagonal_mass(self) -> None:
        rng = np.random.default_rng(17)
        k = rng.standard_normal((25, 25))
        k = k @ k.T + np.eye(25)
        mass = rng.uniform(0.5, 2.0, 25)
        own_values, own_vectors = generalized_diag_eigh(k, mass, method="own")
        reference_values, _ = generalized_diag_eigh(k, mass, method="numpy")
        np.testing.assert_allclose(own_values, reference_values, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(
            own_vectors.T @ (mass[:, None] * own_vectors),
            np.eye(25),
            atol=1e-10,
        )


if __name__ == "__main__":
    unittest.main()

