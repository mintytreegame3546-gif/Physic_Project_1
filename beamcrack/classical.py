"""Classical inverse baselines: nearest neighbours and Gauss--Newton."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .beam import cracked_modes, homogeneous_frequencies
from .config import BeamConfig
from .perturbation import PerturbationModel


class KNNRegressor:
    """Euclidean k-nearest-neighbour regression on frequency-shift vectors."""

    def __init__(self, k: int = 5, *, standardize: bool = True) -> None:
        self.k = k
        self.standardize = standardize

    def fit(self, inputs: np.ndarray, targets: np.ndarray) -> "KNNRegressor":
        inputs = np.asarray(inputs, dtype=float)
        self.mean = inputs.mean(axis=0)
        scale = inputs.std(axis=0)
        self.scale = np.where(scale < 1e-12, 1.0, scale)
        self.train_x = (inputs - self.mean) / self.scale
        self.train_y = np.asarray(targets, dtype=float)
        return self

    def predict(self, inputs: np.ndarray, *, chunk_size: int = 1024) -> np.ndarray:
        inputs = (np.asarray(inputs, dtype=float) - self.mean) / self.scale
        predictions = np.empty((len(inputs), self.train_y.shape[1]))
        train_squared = np.sum(self.train_x**2, axis=1)
        for start in range(0, len(inputs), chunk_size):
            chunk = inputs[start : start + chunk_size]
            distances = (
                np.sum(chunk**2, axis=1)[:, None]
                + train_squared[None, :]
                - 2.0 * chunk @ self.train_x.T
            )
            indices = np.argpartition(distances, self.k - 1, axis=1)[:, : self.k]
            neighbors = self.train_y[indices]
            predictions[start : start + len(chunk)] = neighbors.mean(axis=1)
        return predictions


def _solve_damped_normal_equations(
    jacobian: np.ndarray,
    residual: np.ndarray,
    damping: float,
) -> np.ndarray:
    normal = jacobian.T @ jacobian
    gradient = jacobian.T @ residual
    diagonal = np.maximum(np.diag(normal), 1e-12)
    system = normal + damping * np.diag(diagonal)
    try:
        return np.linalg.solve(system, -gradient)
    except np.linalg.LinAlgError:
        return -np.linalg.lstsq(system, gradient, rcond=None)[0]


def gauss_newton(
    forward: Callable[[np.ndarray], np.ndarray],
    observed: np.ndarray,
    initial: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    *,
    jacobian: Callable[[np.ndarray], np.ndarray] | None = None,
    finite_difference_steps: np.ndarray | None = None,
    max_iterations: int = 80,
    damping: float = 1e-2,
    tolerance: float = 1e-10,
) -> dict:
    """Damped Gauss--Newton / Levenberg--Marquardt with box projection."""

    lower, upper = bounds
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    parameters = np.clip(np.asarray(initial, dtype=float), lower, upper)
    if finite_difference_steps is None:
        finite_difference_steps = np.array([1e-5, 1e-5])

    def evaluate(point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        prediction = np.asarray(forward(point), dtype=float)
        if jacobian is not None:
            matrix = np.asarray(jacobian(point), dtype=float)
        else:
            matrix = np.empty((len(prediction), len(point)))
            for column in range(len(point)):
                shifted = point.copy()
                step = finite_difference_steps[column]
                shifted[column] += step
                shifted = np.clip(shifted, lower, upper)
                actual_step = shifted[column] - point[column]
                if abs(actual_step) < 1e-15:
                    matrix[:, column] = 0.0
                else:
                    matrix[:, column] = (
                        np.asarray(forward(shifted), dtype=float) - prediction
                    ) / actual_step
        return prediction, matrix

    prediction, matrix = evaluate(parameters)
    residual = prediction - observed
    cost = float(residual @ residual)
    history = [cost]

    for _ in range(max_iterations):
        step = _solve_damped_normal_equations(matrix, residual, damping)
        candidate = np.clip(parameters + step, lower, upper)
        candidate_residual = np.asarray(forward(candidate), dtype=float) - observed
        candidate_cost = float(candidate_residual @ candidate_residual)

        if candidate_cost < cost:
            improvement = cost - candidate_cost
            parameters = candidate
            cost = candidate_cost
            residual = candidate_residual
            prediction, matrix = evaluate(parameters)
            damping = max(damping * 0.3, 1e-10)
            history.append(cost)
            if improvement <= tolerance * max(1.0, cost) and np.linalg.norm(step) < 1e-8:
                break
        else:
            damping *= 10.0
            if damping > 1e10:
                break

    return {
        "parameters": parameters,
        "prediction": prediction,
        "cost": cost,
        "iterations": len(history) - 1,
        "history": history,
    }


def multistart_gauss_newton(
    forward: Callable[[np.ndarray], np.ndarray],
    observed: np.ndarray,
    initial_points: list[np.ndarray] | np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    *,
    jacobian: Callable[[np.ndarray], np.ndarray] | None = None,
    finite_difference_steps: np.ndarray | None = None,
    max_iterations: int = 80,
) -> dict:
    fits = [
        gauss_newton(
            forward,
            observed,
            np.asarray(start, dtype=float),
            bounds,
            jacobian=jacobian,
            finite_difference_steps=finite_difference_steps,
            max_iterations=max_iterations,
        )
        for start in initial_points
    ]
    return min(fits, key=lambda fit: fit["cost"])


class PerturbationInverse:
    """Gauss--Newton inversion using the linearised curvature formula."""

    def __init__(
        self,
        model: PerturbationModel,
        cfg: BeamConfig,
        *,
        mode_count: int | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.mode_count = cfg.k_modes if mode_count is None else mode_count
        self.bounds = (
            np.array([cfg.x_min, cfg.d_min]),
            np.array([cfg.x_max, cfg.d_max]),
        )
        self.curvature_weight = (
            self.model.quad_weights[:, None] * self.model.curvatures[:, : self.mode_count] ** 2
        )
        self.curvature_energy = self.model.curvature_energy[: self.mode_count]

    def forward(self, parameters: np.ndarray) -> np.ndarray:
        x_crack, d = parameters
        phi = np.exp(
            -0.5 * ((self.model.x - x_crack) / self.cfg.sigma_absolute) ** 2
        )
        numerator = phi @ self.curvature_weight
        return -0.5 * d * numerator / self.curvature_energy

    def jacobian(self, parameters: np.ndarray) -> np.ndarray:
        x_crack, d = parameters
        phi = np.exp(
            -0.5 * ((self.model.x - x_crack) / self.cfg.sigma_absolute) ** 2
        )
        dphi_dx = phi * (self.model.x - x_crack) / self.cfg.sigma_absolute**2
        numerator = phi @ self.curvature_weight
        derivative_x = (
            -0.5
            * d
            * (dphi_dx @ self.curvature_weight)
            / self.curvature_energy
        )
        derivative_d = -0.5 * numerator / self.curvature_energy
        return np.column_stack([derivative_x, derivative_d])

    def fit(
        self,
        observed: np.ndarray,
        initial_points: list[np.ndarray] | np.ndarray,
    ) -> dict:
        observed = np.asarray(observed)[: self.mode_count]
        return multistart_gauss_newton(
            self.forward,
            observed,
            initial_points,
            self.bounds,
            jacobian=self.jacobian,
        )


class FullModelInverse:
    """Gauss--Newton inversion using the full finite-difference forward model."""

    def __init__(
        self,
        support: str,
        cfg: BeamConfig,
        *,
        mode_count: int | None = None,
        method: str = "numpy",
    ) -> None:
        self.support = support
        self.cfg = cfg
        self.mode_count = cfg.k_modes if mode_count is None else mode_count
        self.method = method
        self.baseline = homogeneous_frequencies(
            support, cfg, count=self.mode_count, method=method
        )
        self.bounds = (
            np.array([cfg.x_min, cfg.d_min]),
            np.array([cfg.x_max, cfg.d_max]),
        )

    def forward(self, parameters: np.ndarray) -> np.ndarray:
        x_crack, d = parameters
        frequencies = cracked_modes(
            self.support,
            float(x_crack),
            float(d),
            self.cfg,
            count=self.mode_count,
            method=self.method,
        )
        return frequencies / self.baseline - 1.0

    def fit(
        self,
        observed: np.ndarray,
        initial_points: list[np.ndarray] | np.ndarray,
        *,
        finite_difference_steps: np.ndarray | None = None,
    ) -> dict:
        observed = np.asarray(observed)[: self.mode_count]
        if finite_difference_steps is None:
            finite_difference_steps = np.array([2e-5, 2e-5])
        return multistart_gauss_newton(
            self.forward,
            observed,
            initial_points,
            self.bounds,
            finite_difference_steps=finite_difference_steps,
        )


def default_initial_points(
    cfg: BeamConfig,
    *,
    x_positions: tuple[float, ...] = (0.15, 0.35, 0.5, 0.65, 0.85),
    d_values: tuple[float, ...] = (0.2, 0.45),
) -> list[np.ndarray]:
    return [
        np.array([x, d])
        for x in x_positions
        for d in d_values
        if cfg.x_min <= x <= cfg.x_max and cfg.d_min <= d <= cfg.d_max
    ]


__all__ = [
    "FullModelInverse",
    "KNNRegressor",
    "PerturbationInverse",
    "default_initial_points",
    "gauss_newton",
    "multistart_gauss_newton",
]
