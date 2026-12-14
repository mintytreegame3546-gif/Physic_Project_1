"""Mixture-density network for the multimodal inverse problem."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mlp import MLP, forward, init_mlp
from .optim import Adam, AdamW, SGD, learning_rate_factor
from .preprocessing import StandardScaler, batches


@dataclass
class MDN:
    network: MLP
    n_components: int


def init_mdn(
    input_dim: int,
    hidden_sizes: tuple[int, ...],
    n_components: int,
    *,
    seed: int = 0,
    activation: str = "relu",
) -> MDN:
    network = init_mlp(
        input_dim,
        hidden_sizes,
        output_dim=5 * n_components,
        seed=seed,
        activation=activation,
    )
    return MDN(network, n_components)


def split_parameters(raw: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logits = raw[:, :n_components]
    means = raw[:, n_components : 3 * n_components].reshape(-1, n_components, 2)
    log_std = raw[:, 3 * n_components : 5 * n_components].reshape(-1, n_components, 2)
    return logits, means, log_std


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    return np.squeeze(maximum, axis=axis) + np.log(
        np.sum(np.exp(values - maximum), axis=axis)
    )


def _softmax(values: np.ndarray, axis: int = 1) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    exponentials = np.exp(values - maximum)
    return exponentials / np.sum(exponentials, axis=axis, keepdims=True)


def mdn_nll_and_grad(
    model: MDN,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    min_log_std: float = -5.0,
    max_log_std: float = 2.0,
) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
    """Compute the Gaussian-mixture negative log-likelihood and gradients."""

    raw, caches = forward(model.network, inputs, cache=True)
    logits, means, raw_log_std = split_parameters(raw, model.n_components)
    log_std_clipped = np.clip(raw_log_std, min_log_std, max_log_std)
    mask = (raw_log_std >= min_log_std) & (raw_log_std <= max_log_std)
    std = np.exp(log_std_clipped)

    log_weights = logits - _logsumexp(logits, axis=1)[:, None]
    difference = targets[:, None, :] - means  # y - mu
    standardized_difference = difference / std
    log_normal = -0.5 * (
        np.log(2.0 * np.pi)
        + 2.0 * log_std_clipped
        + standardized_difference**2
    ).sum(axis=2)
    log_component = log_weights + log_normal
    log_probability = _logsumexp(log_component, axis=1)
    loss = float(-np.mean(log_probability))
    responsibility = _softmax(log_component, axis=1)

    batch_size = inputs.shape[0]
    grad_logits = _softmax(logits, axis=1) - responsibility
    grad_means = (
        -responsibility[:, :, None]
        * (difference / std**2)
        / batch_size
    )
    grad_log_std = (
        responsibility[:, :, None]
        * (1.0 - standardized_difference**2)
        / batch_size
    )
    grad_log_std *= mask

    grad_output = np.concatenate(
        [
            grad_logits / batch_size,
            grad_means.reshape(batch_size, -1),
            grad_log_std.reshape(batch_size, -1),
        ],
        axis=1,
    )

    gradients_w: list[np.ndarray] = []
    gradients_b: list[np.ndarray] = []
    grad = grad_output
    for index in range(len(model.network.weights) - 1, -1, -1):
        previous, z, a = caches[index]
        gradients_w.append(previous.T @ grad)
        gradients_b.append(grad.sum(axis=0))
        if index > 0:
            grad = grad @ model.network.weights[index].T
            if model.network.activation == "relu":
                grad *= caches[index - 1][1] > 0
            else:
                grad *= 1.0 - caches[index - 1][2] ** 2

    gradients_w.reverse()
    gradients_b.reverse()
    parameters = model.network.weights + model.network.biases
    return loss, parameters, gradients_w + gradients_b


def mixture_parameters(
    model: MDN,
    inputs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return component weights, means, and standard deviations."""

    raw = forward(model.network, inputs)
    logits, means, log_std = split_parameters(raw, model.n_components)
    weights = _softmax(logits, axis=1)
    std = np.exp(np.clip(log_std, -5.0, 2.0))
    return weights, means, std


def _copy_mdn(model: MDN) -> MDN:
    return MDN(
        MLP(
            [weight.copy() for weight in model.network.weights],
            [bias.copy() for bias in model.network.biases],
            model.network.activation,
        ),
        model.n_components,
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
class MDNResult:
    model: MDN
    scaler_x: StandardScaler
    scaler_y: StandardScaler
    history: list[dict[str, float]]
    best_epoch: int


def fit_mdn(
    inputs: np.ndarray,
    targets: np.ndarray,
    validation_inputs: np.ndarray,
    validation_targets: np.ndarray,
    *,
    n_components: int = 4,
    hidden_sizes: tuple[int, ...] = (64, 64),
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
) -> MDNResult:
    scaler_x = StandardScaler.fit(inputs)
    scaler_y = StandardScaler.fit(targets)
    normalized_x = scaler_x.transform(inputs)
    normalized_y = scaler_y.transform(targets)
    normalized_val_x = scaler_x.transform(validation_inputs)
    normalized_val_y = scaler_y.transform(validation_targets)

    model = init_mdn(inputs.shape[1], hidden_sizes, n_components, seed=seed)
    optimizer_instance = _make_optimizer(
        optimizer,
        model.network.weights + model.network.biases,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
    )

    history = []
    best_value = np.inf
    best_model = _copy_mdn(model)
    best_epoch = 0
    stale = 0
    for epoch in range(epochs):
        current_lr = lr * learning_rate_factor(schedule, epoch, epochs)
        local_rng = np.random.default_rng(seed + 10_000 + epoch)
        for indices in batches(len(inputs), batch_size, local_rng):
            _, _, gradients = mdn_nll_and_grad(
                model, normalized_x[indices], normalized_y[indices]
            )
            optimizer_instance.step(gradients, lr=current_lr)

        validation_loss, _, _ = mdn_nll_and_grad(
            model, normalized_val_x, normalized_val_y
        )
        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "validation_nll": validation_loss,
            }
        )
        if validation_loss < best_value - 1e-9:
            best_value = validation_loss
            best_model = _copy_mdn(model)
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(
                f"epoch {epoch:4d} lr={current_lr:.3e} "
                f"val_nll={validation_loss:.6f} best={best_value:.6f}",
                flush=True,
            )
        if stale >= patience:
            break

    return MDNResult(best_model, scaler_x, scaler_y, history, best_epoch)


def predict_mdn(
    result: MDNResult, inputs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mixture weights, means, and standard deviations in physical units."""

    normalized = result.scaler_x.transform(inputs)
    weights, means, std = mixture_parameters(result.model, normalized)
    means = result.scaler_y.inverse_transform(means.reshape(-1, 2)).reshape(means.shape)
    std = std * result.scaler_y.scale[None, None, :]
    return weights, means, std


def save_mdn(result: MDNResult, path: str) -> None:
    payload = {}
    for index, (weight, bias) in enumerate(
        zip(result.model.network.weights, result.model.network.biases)
    ):
        payload[f"weight_{index}"] = weight
        payload[f"bias_{index}"] = bias
    payload["scaler_x_mean"] = result.scaler_x.mean
    payload["scaler_x_scale"] = result.scaler_x.scale
    payload["scaler_y_mean"] = result.scaler_y.mean
    payload["scaler_y_scale"] = result.scaler_y.scale
    payload["n_components"] = np.asarray(result.model.n_components)
    payload["activation"] = np.asarray(result.model.network.activation)
    np.savez(path, **payload)


def load_mdn(path: str) -> MDNResult:
    archive = np.load(path, allow_pickle=False)
    n_layers = sum(1 for key in archive.files if key.startswith("weight_"))
    weights = [archive[f"weight_{i}"] for i in range(n_layers)]
    biases = [archive[f"bias_{i}"] for i in range(n_layers)]
    network = MLP(weights, biases, str(archive["activation"]))
    model = MDN(network, int(archive["n_components"]))
    scaler_x = StandardScaler(archive["scaler_x_mean"], archive["scaler_x_scale"])
    scaler_y = StandardScaler(archive["scaler_y_mean"], archive["scaler_y_scale"])
    return MDNResult(model, scaler_x, scaler_y, [], 0)


__all__ = [
    "MDN",
    "MDNResult",
    "fit_mdn",
    "init_mdn",
    "load_mdn",
    "mdn_nll_and_grad",
    "mixture_parameters",
    "predict_mdn",
    "save_mdn",
]
