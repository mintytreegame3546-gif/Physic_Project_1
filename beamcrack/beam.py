"""Finite-difference model of a cracked Euler--Bernoulli beam."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import BeamConfig
from .linalg import (
    diag_generalized_to_standard,
    generalized_diag_eigh,
    refine_first_eigenpairs,
)


def node_coordinates(cfg: BeamConfig) -> np.ndarray:
    return np.linspace(0.0, cfg.length, cfg.n_nodes)


def defect_profile(
    x: np.ndarray,
    x_crack: float,
    cfg: BeamConfig,
    *,
    width: float | None = None,
    profile: str = "gaussian",
) -> np.ndarray:
    """Dimensionless stiffness-loss profile ``phi`` (EI = EI0 * (1 - d phi))."""

    if profile == "gaussian":
        sigma = cfg.sigma_absolute if width is None else width
        return np.exp(-0.5 * ((x - x_crack) / sigma) ** 2)
    if profile in {"rectangle", "rectangular"}:
        half_width = (2.0 * cfg.sigma_absolute if width is None else width) / 2.0
        return (np.abs(x - x_crack) <= half_width).astype(float)
    raise ValueError("profile must be 'gaussian' or 'rectangle'")


def stiffness_field(
    x: np.ndarray,
    x_crack: float,
    d: float,
    cfg: BeamConfig,
    *,
    width: float | None = None,
    profile: str = "gaussian",
) -> np.ndarray:
    """Bending stiffness at mesh nodes."""

    phi = defect_profile(x, x_crack, cfg, width=width, profile=profile)
    return cfg.EI0 * (1.0 - d * phi)


def _assemble_simply_supported(cfg: BeamConfig, eiv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assemble the pentadiagonal matrix for a simply supported beam."""

    # Unknowns are w_1 ... w_{N-1}; curvature at the supported endpoints is zero.
    s = eiv[1:-1] / cfg.h**3
    n_unknown = s.size

    diagonal = 4.0 * s
    diagonal[1:] += s[:-1]
    diagonal[:-1] += s[1:]

    super1 = -2.0 * (s[:-1] + s[1:])
    super2 = s[1:-1]

    k = np.diag(diagonal)
    if n_unknown > 1:
        k += np.diag(super1, 1) + np.diag(super1, -1)
    if n_unknown > 2:
        k += np.diag(super2, 2) + np.diag(super2, -2)

    mass = np.full(n_unknown, cfg.h * cfg.rhoA)
    return k, mass


def _assemble_cantilever(cfg: BeamConfig, eiv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assemble the pentadiagonal matrix for a clamped-free beam."""

    # Unknowns are w_1 ... w_N (w_0 = 0 and w'_0 = 0).  The ghost point
    # w_{-1} = w_1 makes the discrete slope vanish.  Natural conditions at the
    # free end follow from the variational form; the endpoint curvature is zero.
    n = cfg.n_intervals
    # Trapezoidal endpoint weight for the first curvature cell.
    curvature_weights = np.ones(n)
    curvature_weights[0] = 0.5
    a = curvature_weights * eiv[:n] / cfg.h**3

    b0 = np.ones(n)
    b1 = np.zeros(n)
    b2 = np.zeros(n)
    b0[0] = 2.0
    b1[1] = -2.0
    b2[2:] = 1.0
    b1[2:] = -2.0

    diagonal = a * b0**2
    diagonal[:-1] += a[1:] * b1[1:] ** 2
    diagonal[:-2] += a[2:] * b2[2:] ** 2

    super1 = a[1:] * b1[1:] * b0[1:]
    super1[:-1] += a[2:] * b2[2:] * b1[2:]

    super2 = a[2:] * b2[2:] * b0[2:]

    k = np.diag(diagonal)
    k += np.diag(super1, 1) + np.diag(super1, -1)
    k += np.diag(super2, 2) + np.diag(super2, -2)

    mass = np.full(n, cfg.h * cfg.rhoA)
    mass[-1] *= 0.5
    return k, mass


def assemble_operators(
    support: str,
    eiv: np.ndarray,
    cfg: BeamConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(K, diag(M))`` for the requested boundary conditions."""

    if support == "simply_supported":
        return _assemble_simply_supported(cfg, np.asarray(eiv, dtype=float))
    if support == "cantilever":
        return _assemble_cantilever(cfg, np.asarray(eiv, dtype=float))
    raise ValueError("support must be 'simply_supported' or 'cantilever'")


def dense_curvature_operator(support: str, cfg: BeamConfig) -> np.ndarray:
    """Return the dense second-derivative matrix (used by tests and checks)."""

    n = cfg.n_intervals
    if support == "simply_supported":
        p = n - 1
        return (np.diag(np.full(p, -2.0)) + np.diag(np.ones(p - 1), 1) + np.diag(np.ones(p - 1), -1)) / cfg.h**2
    if support == "cantilever":
        b = np.zeros((n, n))
        b[0, 0] = 2.0 / cfg.h**2
        for i in range(1, n):
            if i >= 2:
                b[i, i - 2] = 1.0 / cfg.h**2
            b[i, i - 1] = -2.0 / cfg.h**2
            b[i, i] = 1.0 / cfg.h**2
        return b
    raise ValueError("support must be 'simply_supported' or 'cantilever'")


def dense_curvature_weights(support: str, cfg: BeamConfig) -> np.ndarray:
    if support == "simply_supported":
        return np.ones(cfg.n_intervals - 1)
    if support == "cantilever":
        weights = np.ones(cfg.n_intervals)
        weights[0] = 0.5
        return weights
    raise ValueError("support must be 'simply_supported' or 'cantilever'")


def solve_modes(
    k_matrix: np.ndarray,
    mass_diag: np.ndarray,
    *,
    count: int,
    method: str = "numpy",
    refine: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the first ``count`` frequencies ``omega = sqrt(lambda)`` and modes."""

    eigenvalues, eigenvectors = generalized_diag_eigh(k_matrix, mass_diag, method=method)

    if refine:
        standard = diag_generalized_to_standard(k_matrix, mass_diag)
        refined_values, refined_vectors = refine_first_eigenpairs(
            standard, eigenvalues, eigenvectors * np.sqrt(mass_diag)[:, None], count
        )
        # Convert standard-space vectors back to physical nodal vectors.
        refined_physical = refined_vectors / np.sqrt(mass_diag)[:, None]
        eigenvalues = refined_values
        eigenvectors = refined_physical

    eigenvalues = eigenvalues[:count]
    eigenvectors = eigenvectors[:, :count]
    if np.any(eigenvalues <= 0):
        raise ValueError("non-positive eigenvalue encountered")
    frequencies = np.sqrt(eigenvalues)
    return frequencies, eigenvectors


def homogeneous_frequencies(
    support: str,
    cfg: BeamConfig,
    *,
    count: int | None = None,
    method: str = "numpy",
    refine: bool = False,
) -> np.ndarray:
    """Natural frequencies of the undamaged beam."""

    if count is None:
        count = cfg.k_modes
    eiv = np.full(cfg.n_nodes, cfg.EI0)
    k_matrix, mass_diag = assemble_operators(support, eiv, cfg)
    frequencies, _ = solve_modes(k_matrix, mass_diag, count=count, method=method, refine=refine)
    return frequencies


def cracked_modes(
    support: str,
    x_crack: float,
    d: float,
    cfg: BeamConfig,
    *,
    count: int | None = None,
    width: float | None = None,
    profile: str = "gaussian",
    method: str = "numpy",
    refine: bool = False,
    return_modes: bool = False,
):
    """Solve the forward problem for one damaged beam."""

    if count is None:
        count = cfg.k_modes
    x = node_coordinates(cfg)
    eiv = stiffness_field(x, x_crack, d, cfg, width=width, profile=profile)
    k_matrix, mass_diag = assemble_operators(support, eiv, cfg)
    frequencies, modes = solve_modes(
        k_matrix, mass_diag, count=count, method=method, refine=refine
    )
    if return_modes:
        return frequencies, modes
    return frequencies


@lru_cache(maxsize=8)
def _cached_undamaged_modes(
    support: str,
    n_nodes: int,
    length: float,
    EI0: float,
    rhoA: float,
    count: int,
):
    cfg = BeamConfig(
        length=length, n_nodes=n_nodes, EI0=EI0, rhoA=rhoA, k_modes=count
    )
    return homogeneous_frequencies(support, cfg, count=count, method="numpy")


__all__ = [
    "assemble_operators",
    "cracked_modes",
    "dense_curvature_operator",
    "dense_curvature_weights",
    "defect_profile",
    "homogeneous_frequencies",
    "node_coordinates",
    "solve_modes",
    "stiffness_field",
]
