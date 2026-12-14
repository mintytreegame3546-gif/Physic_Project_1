"""Optimisers used by the neural-network experiments."""

from __future__ import annotations

import numpy as np


class SGD:
    def __init__(
        self,
        parameters: list[np.ndarray],
        *,
        lr: float,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        self.parameters = parameters
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.velocity = [np.zeros_like(p) for p in parameters]

    def step(self, gradients: list[np.ndarray], lr: float | None = None) -> None:
        learning_rate = self.lr if lr is None else lr
        for i, (parameter, gradient) in enumerate(zip(self.parameters, gradients)):
            if self.weight_decay:
                gradient = gradient + self.weight_decay * parameter
            if self.momentum:
                self.velocity[i] = self.momentum * self.velocity[i] + gradient
                direction = (
                    gradient + self.momentum * self.velocity[i]
                    if self.nesterov
                    else self.velocity[i]
                )
            else:
                direction = gradient
            parameter -= learning_rate * direction


class Adam:
    def __init__(
        self,
        parameters: list[np.ndarray],
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        epsilon: float = 1e-8,
        weight_decay: float = 0.0,
        decoupled_weight_decay: bool = False,
    ) -> None:
        self.parameters = parameters
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.decoupled_weight_decay = decoupled_weight_decay
        self.first_moment = [np.zeros_like(p) for p in parameters]
        self.second_moment = [np.zeros_like(p) for p in parameters]
        self.t = 0

    def step(self, gradients: list[np.ndarray], lr: float | None = None) -> None:
        learning_rate = self.lr if lr is None else lr
        self.t += 1
        bias1 = 1.0 - self.beta1**self.t
        bias2 = 1.0 - self.beta2**self.t
        for i, (parameter, gradient) in enumerate(zip(self.parameters, gradients)):
            if self.weight_decay and self.decoupled_weight_decay:
                parameter *= 1.0 - learning_rate * self.weight_decay
            elif self.weight_decay:
                gradient = gradient + self.weight_decay * parameter
            self.first_moment[i] = self.beta1 * self.first_moment[i] + (1.0 - self.beta1) * gradient
            self.second_moment[i] = self.beta2 * self.second_moment[i] + (1.0 - self.beta2) * gradient**2
            m_hat = self.first_moment[i] / bias1
            v_hat = self.second_moment[i] / bias2
            parameter -= learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


class AdamW(Adam):
    def __init__(self, parameters: list[np.ndarray], *, lr: float, weight_decay: float, **kwargs) -> None:
        super().__init__(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
            decoupled_weight_decay=True,
            **kwargs,
        )


def learning_rate_factor(schedule: str, epoch: int, total_epochs: int) -> float:
    """Learning-rate factor for the constant/decaying schedules."""

    if schedule == "constant":
        return 1.0
    fraction = (epoch + 1) / max(total_epochs, 1)
    if schedule == "step":
        if fraction >= 0.75:
            return 0.25
        if fraction >= 0.5:
            return 0.5
        return 1.0
    if schedule == "exponential":
        return 0.5 ** (epoch // max(1, total_epochs // 4))
    if schedule == "cosine":
        return 0.5 * (1.0 + np.cos(np.pi * epoch / max(total_epochs - 1, 1)))
    raise ValueError("schedule must be constant, step, exponential, or cosine")


__all__ = ["Adam", "AdamW", "SGD", "learning_rate_factor"]

