"""Shared configuration for the B1 beam-crack project."""

from __future__ import annotations

from dataclasses import dataclass


SUPPORTED_BEAMS = ("simply_supported", "cantilever")


@dataclass(frozen=True)
class BeamConfig:
    """Parameters of the dimensionless forward problem.

    Length is measured in units of ``L`` and ``sigma`` is specified as a
    fraction of the beam length, exactly as in the assignment (sigma = 0.02 L).
    """

    length: float = 1.0
    n_nodes: int = 201
    sigma: float = 0.02
    EI0: float = 1.0
    rhoA: float = 1.0

    k_modes: int = 10
    x_min: float = 0.05
    x_max: float = 0.95
    d_min: float = 0.1
    d_max: float = 0.6
    noise_max: float = 0.005

    dataset_size: int = 15_000
    seed: int = 20261214

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError("length must be positive")
        if self.n_nodes < 8:
            raise ValueError("at least 8 nodes are required")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        if self.EI0 <= 0 or self.rhoA <= 0:
            raise ValueError("EI0 and rhoA must be positive")
        if not 1 <= self.k_modes <= self.n_nodes - 3:
            raise ValueError("k_modes is outside the available spectrum")
        if not (0 <= self.x_min < self.x_max <= self.length):
            raise ValueError("crack-position bounds must lie inside the beam")
        if not (0 <= self.d_min < self.d_max <= 1):
            raise ValueError("stiffness-reduction bounds are invalid")
        if self.noise_max < 0:
            raise ValueError("noise_max cannot be negative")
        if self.dataset_size <= 0:
            raise ValueError("dataset_size must be positive")

    @property
    def n_intervals(self) -> int:
        return self.n_nodes - 1

    @property
    def h(self) -> float:
        return self.length / self.n_intervals

    @property
    def sigma_absolute(self) -> float:
        return self.sigma * self.length

