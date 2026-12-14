"""Analytical reference frequencies for the homogeneous beam."""

from __future__ import annotations

import numpy as np


def cantilever_beta_roots(count: int, *, upper: float = 30.0, samples: int = 200_000) -> np.ndarray:
    """First positive roots of ``cosh(beta) cos(beta) + 1 = 0``."""

    def function(value: float) -> float:
        return float(np.cosh(value) * np.cos(value) + 1.0)

    roots = []
    previous = 0.05
    for value in np.linspace(0.05, upper, samples):
        if function(previous) * function(float(value)) <= 0.0:
            low, high = previous, float(value)
            for _ in range(80):
                midpoint = 0.5 * (low + high)
                if function(low) * function(midpoint) <= 0.0:
                    high = midpoint
                else:
                    low = midpoint
            roots.append(0.5 * (low + high))
            if len(roots) == count:
                break
        previous = float(value)
    return np.asarray(roots)


def cantilever_frequencies(count: int) -> np.ndarray:
    """Undamaged cantilever frequencies for unit ``L, EI, rho A``."""

    return cantilever_beta_roots(count) ** 2


def simply_supported_frequencies(count: int) -> np.ndarray:
    """Undamaged simply supported frequencies for unit ``L, EI, rho A``."""

    return (np.pi * np.arange(1, count + 1)) ** 2


def clamped_clamped_beta_roots(
    count: int, *, upper: float = 30.0, samples: int = 200_000
) -> np.ndarray:
    """First positive roots of ``cosh(beta) cos(beta) - 1 = 0``."""

    def function(value: float) -> float:
        return float(np.cosh(value) * np.cos(value) - 1.0)

    roots = []
    previous = 0.05
    for value in np.linspace(0.05, upper, samples):
        if function(previous) * function(float(value)) <= 0.0:
            low, high = previous, float(value)
            for _ in range(80):
                midpoint = 0.5 * (low + high)
                if function(low) * function(midpoint) <= 0.0:
                    high = midpoint
                else:
                    low = midpoint
            roots.append(0.5 * (low + high))
            if len(roots) == count:
                break
        previous = float(value)
    return np.asarray(roots)


__all__ = [
    "cantilever_beta_roots",
    "cantilever_frequencies",
    "clamped_clamped_beta_roots",
    "simply_supported_frequencies",
]
