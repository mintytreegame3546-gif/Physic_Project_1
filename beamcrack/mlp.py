"""A small fully connected multilayer perceptron trained with MSE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .optim import Adam, AdamW, SGD, learning_rate_factor
from .preprocessing import StandardScaler, batches


@dataclass
class MLP:
    weights: list[np.ndarray]
    biases: list[np.ndarray]
    activation: str = "relu"


def init_mlp(
    input_dim: int,
    hidden_sizes: tuple[int, ...],
    output_dim: int,
    *,
    seed: int = 0,
    activation: str = "relu",
) -> MLP:
    rng = np.random.default_rng(seed)
    dimensions = [input_dim, *hidden_sizes, output_dim]
    weights = []
    biases = []
    for index, (fan_in, fan_out) in enumerate(zip(dimensions[:-1], dimensions[1:])):
        gain = 2.0 if activation == "relu" and index < len(dimensions) - 2 else 1.0
        scale = np.sqrt(gain / fan_in)
        if index == len(dimensions) - 2:
            scale *= 0.5
        weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
        biases.append(np.zeros(fan_out))
    return MLP(weights, biases, activation)


def _activate(z: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return np.maximum(z, 0.0)
    if activation == "tanh":
        return np.tanh(z)
    raise ValueError("activation must be relu or tanh")


def forward(model: MLP, inputs: np.ndarray, *, cache: bool = False):
    """Run the network; optionally return forward-pass activations."""

    h = np.asarray(inputs, dtype=float)
    caches: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
    last = len(model.weights) - 1
    for index, (weight, bias) in enumerate(zip(model.weights, model.biases)):
        z = h @ weight + bias
        if index == last:
            output = z
            if cache:
                caches.append((h, z, None))
        else:
            a = _activate(z, model.activation)
            if cache:
                caches.append((h, z, a))
            h = a
    if cache:
        return output, caches
    return output


def mse_loss_and_grad(
    model: MLP, inputs: np.ndarray, targets: np.ndarray
) -> tuple[float, list[np.ndarray], list[np.ndarray], np.ndarray]:
    output, caches = forward(model, inputs, cache=True)
    difference = output - targets
    loss = float(np.mean(difference**2))
    grad = 2.0 * difference / difference.size

    gradients_w: list[np.ndarray] = []
    gradients_b: list[np.ndarray] = []
    for index in range(len(model.weights) - 1, -1, -1):
        previous, z, a = caches[index]
        gradients_w.append(previous.T @ grad)
        gradients_b.append(grad.sum(axis=0))
        if index > 0:
            grad = grad @ model.weights[index].T
            if model.activation == "relu":
                grad *= caches[index - 1][1] > 0
            else:
                grad *= 1.0 - caches[index - 1][2] ** 2

    gradients_w.reverse()
    gradients_b.reverse()
    gradients = gradients_w + gradients_b
    parameters = model.weights + model.biases
    return loss, parameters, gradients, output


def _copy_model(model: MLP) -> MLP:
    return MLP(
        [weight.copy() for weight in model.weights],
        [bias.copy() for bias in model.biases],
        model.activation,
    )


def _make_optimizer(
    name: str,
    parameters: list[np.ndarray],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
):
    key = name.lower()
    if key == "adam":
        return Adam(parameters, lr=lr, weight_decay=weight_decay)
    if key == "adamw":
        return AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if key in {"sgd", "sgd_momentum"}:
        return SGD(parameters, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError("optimizer must be sgd, adam, or adamw")


@dataclass
class MLPResult:
    model: MLP
    scaler_x: StandardScaler
    scaler_y: StandardScaler
    history: list[dict[str, float]]
    best_epoch: int


def fit_mlp(
    inputs: np.ndarray,
    targets: np.ndarray,
    validation_inputs: np.ndarray,
    validation_targets: np.ndarray,
    *,
    hidden_sizes: tuple[int, ...] = (128, 128),
    epochs: int = 150,
    batch_size: int = 256,
    lr: float = 1e-3,
    optimizer: str = "adam",
    weight_decay: float = 0.0,
    momentum: float = 0.9,
    schedule: str = "constant",
    patience: int = 20,
    seed: int = 0,
    verbose: bool = False,
) -> MLPResult:
    """Fit an MLP regressor with MSE loss."""

    scaler_x = StandardScaler.fit(inputs)
    scaler_y = StandardScaler.fit(targets)
    normalized_x = scaler_x.transform(inputs)
    normalized_y = scaler_y.transform(targets)
    normalized_val_x = scaler_x.transform(validation_inputs)
    normalized_val_y = scaler_y.transform(validation_targets)

    model = init_mlp(inputs.shape[1], hidden_sizes, targets.shape[1], seed=seed)
    rng = np.random.default_rng(seed + 1000)
    optimizer_instance = _make_optimizer(
        optimizer,
        model.weights + model.biases,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
    )

    history = []
    best_value = np.inf
    best_model = _copy_model(model)
    best_epoch = 0
    stale = 0
    for epoch in range(epochs):
        current_lr = lr * learning_rate_factor(schedule, epoch, epochs)
        local_rng = np.random.default_rng(seed + 10_000 + epoch)
        for indices in batches(len(inputs), batch_size, local_rng):
            _, _, gradients, _ = mse_loss_and_grad(
                model, normalized_x[indices], normalized_y[indices]
            )
            optimizer_instance.step(gradients, lr=current_lr)

        validation_prediction = forward(model, normalized_val_x)
        validation_loss = float(
            np.mean((validation_prediction - normalized_val_y) ** 2)
        )
        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "validation_mse": validation_loss,
            }
        )
        if validation_loss < best_value - 1e-9:
            best_value = validation_loss
            best_model = _copy_model(model)
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(
                f"epoch {epoch:4d} lr={current_lr:.3e} "
                f"val_mse={validation_loss:.6f} best={best_value:.6f}",
                flush=True,
            )
        if stale >= patience:
            break

    return MLPResult(
        model=best_model,
        scaler_x=scaler_x,
        scaler_y=scaler_y,
        history=history,
        best_epoch=best_epoch,
    )


def predict_mlp(result: MLPResult, inputs: np.ndarray) -> np.ndarray:
    normalized = result.scaler_x.transform(inputs)
    normalized_output = forward(result.model, normalized)
    return result.scaler_y.inverse_transform(normalized_output)


def save_mlp(result: MLPResult, path: str) -> None:
    payload = {}
    for index, (weight, bias) in enumerate(zip(result.model.weights, result.model.biases)):
        payload[f"weight_{index}"] = weight
        payload[f"bias_{index}"] = bias
    payload["scaler_x_mean"] = result.scaler_x.mean
    payload["scaler_x_scale"] = result.scaler_x.scale
    payload["scaler_y_mean"] = result.scaler_y.mean
    payload["scaler_y_scale"] = result.scaler_y.scale
    payload["hidden_sizes"] = np.asarray([w.shape[0] for w in result.model.weights[:-1]])
    payload["activation"] = np.asarray(result.model.activation)
    np.savez(path, **payload)


def load_mlp(path: str) -> MLPResult:
    archive = np.load(path, allow_pickle=False)
    n_layers = sum(1 for key in archive.files if key.startswith("weight_"))
    weights = [archive[f"weight_{i}"] for i in range(n_layers)]
    biases = [archive[f"bias_{i}"] for i in range(n_layers)]
    model = MLP(weights, biases, str(archive["activation"]))
    scaler_x = StandardScaler(archive["scaler_x_mean"], archive["scaler_x_scale"])
    scaler_y = StandardScaler(archive["scaler_y_mean"], archive["scaler_y_scale"])
    return MLPResult(model, scaler_x, scaler_y, [], 0)


__all__ = [
    "MLP",
    "MLPResult",
    "fit_mlp",
    "forward",
    "load_mlp",
    "mse_loss_and_grad",
    "predict_mlp",
    "save_mlp",
]
