"""First-order perturbation theory for a small local stiffness loss."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .beam import defect_profile, node_coordinates, solve_modes, assemble_operators
from .config import BeamConfig


def simpson_weights(n_intervals: int, h: float) -> np.ndarray:
    """Composite Simpson weights on a uniform grid.

    ``n_intervals`` must be even.  The returned weights integrate nodal values
    over ``[0, n_intervals * h]``.
    """

    if n_intervals <= 0 or n_intervals % 2:
        raise ValueError("composite Simpson requires a positive even number of intervals")
    weights = np.ones(n_intervals + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    return weights * h / 3.0


def simpson_integral(values: np.ndarray, h: float, *, axis: int = 0) -> np.ndarray:
    """Integrate sampled values with composite Simpson's rule."""

    values = np.asarray(values)
    n_intervals = values.shape[axis] - 1
    weights = simpson_weights(n_intervals, h)
    shape = [1] * values.ndim
    shape[axis] = -1
    return np.sum(values * weights.reshape(shape), axis=axis)


def nodal_curvatures(support: str, modes: np.ndarray, cfg: BeamConfig) -> np.ndarray:
    """Reconstruct the full nodal curvature field from modal amplitudes.

    For the simply supported beam the moments at the supports are zero, so
    ``kappa = W''`` vanishes at both endpoints.  For the cantilever the slope
    at the clamp is zero and the free-end moment is zero.
    """

    modes = np.asarray(modes, dtype=float)
    one_mode = modes.ndim == 1
    if one_mode:
        modes = modes[:, None]
    n = cfg.n_intervals
    h2 = cfg.h**2
    curvature = np.zeros((cfg.n_nodes, modes.shape[1]))

    if support == "simply_supported":
        full = np.zeros((cfg.n_nodes, modes.shape[1]))
        full[1:-1, :] = modes
        curvature[1:-1, :] = (full[:-2, :] - 2.0 * full[1:-1, :] + full[2:, :]) / h2
    elif support == "cantilever":
        full = np.zeros((cfg.n_nodes, modes.shape[1]))
        full[1:, :] = modes
        curvature[0, :] = 2.0 * full[1, :] / h2
        curvature[1:-1, :] = (full[:-2, :] - 2.0 * full[1:-1, :] + full[2:, :]) / h2
        # Natural boundary condition W''(L)=0.
        curvature[-1, :] = 0.0
    else:
        raise ValueError("unsupported boundary condition")

    return curvature[:, 0] if one_mode else curvature


@dataclass
class PerturbationModel:
    """Linearised forward model around the undamaged beam."""

    support: str
    cfg: BeamConfig
    frequencies: np.ndarray
    modes: np.ndarray
    curvatures: np.ndarray
    curvature_energy: np.ndarray
    x: np.ndarray

    @property
    def quad_weights(self) -> np.ndarray:
        return simpson_weights(self.cfg.n_intervals, self.cfg.h)

    def relative_shifts(
        self,
        x_crack: float,
        d: float,
        *,
        width: float | None = None,
        profile: str = "gaussian",
    ) -> np.ndarray:
        """Return first-order relative frequency shifts for all stored modes."""

        phi = defect_profile(self.x, x_crack, self.cfg, width=width, profile=profile)
        numerator = simpson_integral(phi[:, None] * self.curvatures**2, self.cfg.h)
        return -0.5 * d * numerator / self.curvature_energy

    def relative_shifts_and_jacobian(
        self,
        x_crack: float,
        d: float,
        *,
        width: float | None = None,
        profile: str = "gaussian",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return shifts and their derivatives with respect to ``(x_crack, d)``."""

        sigma = self.cfg.sigma_absolute if width is None else width
        phi = defect_profile(
            self.x, x_crack, self.cfg, width=width, profile=profile
        )
        weighted = self.curvatures**2
        weights = self.quad_weights
        numerator = np.sum(weights[:, None] * phi[:, None] * weighted, axis=0)
        shifts = -0.5 * d * numerator / self.curvature_energy

        if profile == "gaussian":
            dphi_dx = phi * (self.x - x_crack) / sigma**2
        elif profile in {"rectangle", "rectangular"}:
            dphi_dx = np.zeros_like(phi)
        else:
            raise ValueError("unsupported crack profile")

        dnumerator_dx = np.sum(
            weights[:, None] * dphi_dx[:, None] * weighted, axis=0
        )
        derivative_x = -0.5 * d * dnumerator_dx / self.curvature_energy
        derivative_d = -0.5 * numerator / self.curvature_energy
        jacobian = np.column_stack([derivative_x, derivative_d])
        return shifts, jacobian


def build_perturbation_model(
    support: str,
    cfg: BeamConfig,
    *,
    count: int | None = None,
    method: str = "numpy",
    refine: bool = False,
) -> PerturbationModel:
    if count is None:
        count = cfg.k_modes
    eiv = np.full(cfg.n_nodes, cfg.EI0)
    k_matrix, mass_diag = assemble_operators(support, eiv, cfg)
    frequencies, modes = solve_modes(
        k_matrix, mass_diag, count=count, method=method, refine=refine
    )
    curvatures = nodal_curvatures(support, modes, cfg)
    curvature_energy = simpson_integral(curvatures**2, cfg.h)
    return PerturbationModel(
        support=support,
        cfg=cfg,
        frequencies=frequencies,
        modes=modes,
        curvatures=curvatures,
        curvature_energy=curvature_energy,
        x=node_coordinates(cfg),
    )


__all__ = [
    "PerturbationModel",
    "build_perturbation_model",
    "nodal_curvatures",
    "simpson_integral",
    "simpson_weights",
]
