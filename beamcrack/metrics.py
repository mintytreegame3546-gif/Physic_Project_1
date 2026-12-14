"""Evaluation metrics for deterministic and probabilistic predictions."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def symmetry_aware_position_error(
    predicted_x: np.ndarray,
    true_x: np.ndarray,
    length: float = 1.0,
) -> np.ndarray:
    """Error to the nearer of the two mirror positions ``x`` and ``L-x``."""

    predicted_x = np.asarray(predicted_x)
    true_x = np.asarray(true_x)
    return np.minimum(
        np.abs(predicted_x - true_x),
        np.abs(predicted_x - (length - true_x)),
    )


def error_summary(
    predicted: np.ndarray,
    true: np.ndarray,
    *,
    predicted_x: np.ndarray | None = None,
    true_x: np.ndarray | None = None,
    length: float = 1.0,
) -> dict[str, float]:
    predicted = np.asarray(predicted)
    true = np.asarray(true)
    if predicted.ndim == 1:
        predicted = predicted[:, None]
        true = true[:, None]
    difference = predicted - true
    result = {
        "mae_x": float(np.mean(np.abs(difference[:, 0]))),
        "rmse_x": float(np.sqrt(np.mean(difference[:, 0] ** 2))),
        "mae_d": float(np.mean(np.abs(difference[:, 1]))),
        "rmse_d": float(np.sqrt(np.mean(difference[:, 1] ** 2))),
    }
    if predicted_x is not None and true_x is not None:
        result["mae_x_symmetry"] = float(
            np.mean(symmetry_aware_position_error(predicted_x, true_x, length))
        )
    return result


def _mixture_log_probability(
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    weights = np.asarray(weights)
    means = np.asarray(means)
    stds = np.asarray(stds)
    targets = np.asarray(targets)
    log_weights = np.log(np.clip(weights, 1e-300, None))
    difference = targets[:, None, :] - means
    log_normal = -0.5 * (
        np.log(2.0 * np.pi) + 2.0 * np.log(stds) + (difference / stds) ** 2
    ).sum(axis=2)
    component = log_weights + log_normal
    maximum = np.max(component, axis=1, keepdims=True)
    return np.squeeze(maximum, axis=1) + np.log(
        np.sum(np.exp(component - maximum), axis=1)
    )


def mixture_nll(
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Mean negative log-likelihood in physical units."""

    return float(-np.mean(_mixture_log_probability(weights, means, stds, targets)))


def mixture_point_estimate(
    weights: np.ndarray,
    means: np.ndarray,
) -> np.ndarray:
    """Return the mean of the mixture component with the largest weight."""

    indices = np.argmax(weights, axis=1)
    return means[np.arange(len(indices)), indices]


def mixture_cdf(
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Marginal CDF of a one-dimensional Gaussian mixture for each row."""

    weights = np.asarray(weights)
    means = np.asarray(means)
    stds = np.asarray(stds)
    values = np.asarray(values)
    standardized = (values[:, None] - means) / stds
    return np.sum(weights * ndtr(standardized), axis=1)


def mixture_quantiles(
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    quantiles: tuple[float, ...] = (0.05, 0.95),
    *,
    iterations: int = 60,
) -> list[np.ndarray]:
    """Numerically invert the marginal mixture CDF for each row."""

    weights = np.asarray(weights)
    means = np.asarray(means)
    stds = np.asarray(stds)
    results = []
    lower = np.min(means - 8.0 * stds, axis=1)
    upper = np.max(means + 8.0 * stds, axis=1)
    for quantile in quantiles:
        lo = lower.copy()
        hi = upper.copy()
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            cdf = mixture_cdf(weights, means, stds, mid)
            below = cdf < quantile
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        results.append(0.5 * (lo + hi))
    return results


def mixture_coverage(
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    targets: np.ndarray,
    *,
    level: float = 0.9,
) -> float:
    alpha = 0.5 * (1.0 - level)
    lower, upper = mixture_quantiles(
        weights, means, stds, quantiles=(alpha, 1.0 - alpha)
    )
    return float(np.mean((targets >= lower) & (targets <= upper)))


__all__ = [
    "error_summary",
    "mixture_coverage",
    "mixture_cdf",
    "mixture_nll",
    "mixture_point_estimate",
    "mixture_quantiles",
    "symmetry_aware_position_error",
]
