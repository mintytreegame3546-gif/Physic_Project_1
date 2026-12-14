"""Small, transparent linear-algebra routines used by the project.

The assignment explicitly asks for:

* a QR/QL eigenvalue algorithm implemented locally;
* an inverse power method implemented locally;
* an LU decomposition implemented locally.

The dense symmetric solver below is intentionally independent of
``numpy.linalg.eigh``.  Library eigensolvers are only used for the speed-up
allowed by the assignment after the validation runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class LUFactorization:
    """LU factorization of a matrix with partial pivoting."""

    lu: np.ndarray
    piv: np.ndarray


def lu_factor(matrix: np.ndarray) -> LUFactorization:
    """Factor ``matrix`` as ``P A = L U`` with partial pivoting."""

    a = np.array(matrix, dtype=float, copy=True)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("lu_factor expects a square matrix")
    n = a.shape[0]
    piv = np.arange(n, dtype=int)

    for k in range(n):
        pivot = int(np.argmax(np.abs(a[k:, k]))) + k
        if abs(a[pivot, k]) < np.finfo(float).tiny * 1e4:
            raise np.linalg.LinAlgError("matrix is numerically singular")
        if pivot != k:
            a[[k, pivot], :] = a[[pivot, k], :]
            piv[[k, pivot]] = piv[[pivot, k]]

        factors = a[k + 1 :, k] / a[k, k]
        a[k + 1 :, k] = factors
        if k + 1 < n:
            a[k + 1 :, k + 1 :] -= np.outer(factors, a[k, k + 1 :])

    return LUFactorization(a, piv)


def lu_solve(factorization: LUFactorization, rhs: np.ndarray) -> np.ndarray:
    """Solve ``A x = rhs`` using a precomputed LU factorization."""

    lu = factorization.lu
    n = lu.shape[0]
    b = np.asarray(rhs, dtype=float)
    if b.ndim == 1:
        if b.shape[0] != n:
            raise ValueError("right-hand side has incompatible shape")
        b = b.copy()
        b = b[factorization.piv]
        y = b.copy()
        for i in range(1, n):
            y[i] -= lu[i, :i] @ y[:i]
        x = y.copy()
        for i in range(n - 1, -1, -1):
            x[i] = (x[i] - lu[i, i + 1 :] @ x[i + 1 :]) / lu[i, i]
        return x

    if b.ndim == 2:
        if b.shape[0] != n:
            raise ValueError("right-hand side has incompatible shape")
        result = np.empty_like(b, dtype=float)
        for column in range(b.shape[1]):
            result[:, column] = lu_solve(factorization, b[:, column])
        return result

    raise ValueError("right-hand side must be a vector or a matrix")


def _householder_tridiagonalize(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce a real symmetric matrix to tridiagonal form.

    Returns the diagonal, the first off-diagonal, and the accumulated
    orthogonal transformation ``Q`` such that ``Q.T @ A @ Q`` is tridiagonal.
    """

    a_copy = np.array(a, dtype=float, copy=True)
    a = 0.5 * (a_copy + a_copy.T)
    n = a.shape[0]
    q = np.eye(n)

    for k in range(n - 2):
        x = a[k + 1 :, k].copy()
        if np.linalg.norm(x) == 0.0:
            continue

        alpha = -np.copysign(np.linalg.norm(x), x[0])
        v = x
        v[0] -= alpha
        v_norm2 = float(v @ v)
        if v_norm2 <= np.finfo(float).eps * max(1.0, float(np.linalg.norm(a))):
            continue

        # Left multiplication: A <- (I - 2 vv^T / v^T v) A
        w = 2.0 * (a[k + 1 :, :].T @ v) / v_norm2
        a[k + 1 :, :] -= np.outer(v, w)

        # Right multiplication: A <- A (I - 2 vv^T / v^T v)
        w = 2.0 * (a[:, k + 1 :] @ v) / v_norm2
        a[:, k + 1 :] -= np.outer(w, v)

        # Accumulate Q <- Q (I - 2 vv^T / v^T v)
        w = 2.0 * (q[:, k + 1 :] @ v) / v_norm2
        q[:, k + 1 :] -= np.outer(w, v)

        a = 0.5 * (a + a.T)
        a[k + 2 :, k] = 0.0
        a[k, k + 2 :] = 0.0

    diagonal = np.diag(a).copy()
    off_diagonal = np.diag(a, 1).copy() if n > 1 else np.empty(0)
    return diagonal, off_diagonal, q


def symmetric_qr_eigh(
    a: np.ndarray,
    *,
    max_sweeps_per_eigenvalue: int = 200,
    tolerance: float = 1e-14,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric eigensolver using Householder reduction and implicit QL/QR.

    This is the classical tridiagonal QR/QL algorithm (Wilkinson shift).
    It is used to verify the forward model and to supply starting vectors for
    inverse iteration.
    """

    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("symmetric_qr_eigh expects a square matrix")
    if not np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        raise ValueError("matrix must be symmetric")

    diagonal, off_diagonal, q = _householder_tridiagonalize(a)
    n = len(diagonal)
    d = diagonal.copy()
    e = np.zeros(n)
    if n > 1:
        e[:-1] = off_diagonal
    z = q

    eps = np.finfo(float).eps
    f = 0.0
    tst1 = 0.0
    for l in range(n):
        tst1 = max(tst1, abs(d[l]) + abs(e[l]))
        m = l
        while m < n and abs(e[m]) > eps * tst1:
            m += 1
        if m > l:
            iterations = 0
            while True:
                iterations += 1
                if iterations > max_sweeps_per_eigenvalue:
                    raise RuntimeError("QL/QR iteration did not converge")

                g = d[l]
                p = (d[l + 1] - g) / (2.0 * e[l])
                r = np.hypot(p, 1.0)
                if p < 0:
                    r = -r
                d[l] = e[l] / (p + r)
                d[l + 1] = e[l] * (p + r)
                dl1 = d[l + 1]
                h = g - d[l]
                if l + 2 < n:
                    d[l + 2 :] -= h
                f += h

                p = d[m]
                c = 1.0
                c2 = 1.0
                c3 = 1.0
                el1 = e[l + 1]
                s = 0.0
                s2 = 0.0

                for i in range(m - 1, l - 1, -1):
                    c3 = c2
                    c2 = c
                    s2 = s
                    g = c * e[i]
                    h = c * p
                    r = np.hypot(p, e[i])
                    e[i + 1] = s * r
                    s = e[i] / r
                    c = p / r
                    p = c * d[i] - s * g
                    d[i + 1] = h + s * (c * g + s * d[i])

                    old_z = z[:, i + 1].copy()
                    z[:, i + 1] = s * z[:, i] + c * old_z
                    z[:, i] = c * z[:, i] - s * old_z

                p = -s * s2 * c3 * el1 * e[l] / dl1
                e[l] = s * p
                d[l] = c * p
                if abs(e[l]) <= eps * tst1:
                    break

        d[l] += f
        e[l] = 0.0

    order = np.argsort(d)
    return d[order], z[:, order]


def diag_generalized_to_standard(k: np.ndarray, m_diag: np.ndarray) -> np.ndarray:
    """Return ``M^{-1/2} K M^{-1/2}`` for diagonal positive ``M``."""

    m_diag = np.asarray(m_diag, dtype=float)
    if np.any(m_diag <= 0):
        raise ValueError("mass matrix diagonal must be positive")
    inv_sqrt = 1.0 / np.sqrt(m_diag)
    return (k * inv_sqrt[:, None]) * inv_sqrt[None, :]


def generalized_diag_eigh(
    k: np.ndarray,
    m_diag: np.ndarray,
    *,
    method: str = "own",
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``K x = lambda M x`` for diagonal positive ``M``.

    ``method='own'`` uses the local symmetric QR/QL algorithm.  ``method='numpy'``
    is the library reference used for the large dataset.
    """

    a = diag_generalized_to_standard(k, m_diag)
    if method == "own":
        eigenvalues, eigenvectors = symmetric_qr_eigh(a)
    elif method == "numpy":
        eigenvalues, eigenvectors = np.linalg.eigh(a)
    else:
        raise ValueError("method must be 'own' or 'numpy'")

    # If y is an eigenvector of M^{-1/2} K M^{-1/2}, then x = M^{-1/2} y
    # is an M-normalised eigenvector of the original problem.
    eigenvectors = eigenvectors / np.sqrt(m_diag)[:, None]
    return eigenvalues, eigenvectors


def inverse_power(
    a: np.ndarray,
    sigma: float,
    initial_vector: np.ndarray | None = None,
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-12,
) -> tuple[float, np.ndarray, int]:
    """Refine an eigenpair with inverse iteration and a local LU solve."""

    a = np.asarray(a, dtype=float)
    n = a.shape[0]
    if initial_vector is None:
        rng = np.random.default_rng(0)
        v = rng.standard_normal(n)
    else:
        v = np.asarray(initial_vector, dtype=float).copy()
    v /= np.linalg.norm(v)

    factorization = lu_factor(a - sigma * np.eye(n))
    eigenvalue = float(v @ (a @ v))
    previous = np.inf

    for iteration in range(1, max_iterations + 1):
        v = lu_solve(factorization, v)
        v /= np.linalg.norm(v)
        eigenvalue = float(v @ (a @ v))
        if abs(eigenvalue - previous) <= tolerance * max(1.0, abs(eigenvalue)):
            return eigenvalue, v, iteration
        previous = eigenvalue

    return eigenvalue, v, max_iterations


def refine_first_eigenpairs(
    a: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine the first ``count`` eigenpairs by inverse iteration."""

    n = a.shape[0]
    refined_values = np.empty(count)
    refined_vectors = np.empty((n, count))

    for i in range(count):
        gap_down = eigenvalues[i] - eigenvalues[i - 1] if i > 0 else np.inf
        gap_up = eigenvalues[i + 1] - eigenvalues[i] if i + 1 < n else np.inf
        gap = min(gap_down, gap_up)
        shift = eigenvalues[i] - max(1e-8 * max(1.0, abs(eigenvalues[i])), 1e-4 * gap if np.isfinite(gap) else 0.0)
        value, vector, _ = inverse_power(a, shift, eigenvectors[:, i])
        refined_values[i] = value
        refined_vectors[:, i] = vector

    order = np.argsort(refined_values)
    return refined_values[order], refined_vectors[:, order]


__all__ = [
    "LUFactorization",
    "diag_generalized_to_standard",
    "generalized_diag_eigh",
    "inverse_power",
    "lu_factor",
    "lu_solve",
    "refine_first_eigenpairs",
    "symmetric_qr_eigh",
]
