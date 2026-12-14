"""Report-ready figures for the B1 project."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .beam import node_coordinates
from .config import BeamConfig
from .perturbation import PerturbationModel, nodal_curvatures


SUPPORT_TITLES = {
    "simply_supported": "Шарнирно опёртая балка",
    "cantilever": "Консольная балка",
}


def support_title(support: str, *, lower: bool = False) -> str:
    title = SUPPORT_TITLES.get(support, support.replace("_", " "))
    return title.lower() if lower else title


def _save(figure: plt.Figure, path: str | Path, dpi: int = 200) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def full_mode_shapes(
    support: str, modes: np.ndarray, cfg: BeamConfig
) -> np.ndarray:
    """Map reduced modal vectors back to all mesh nodes."""

    modes = np.asarray(modes)
    if modes.ndim == 1:
        modes = modes[:, None]
    full = np.zeros((cfg.n_nodes, modes.shape[1]))
    if support == "simply_supported":
        full[1:-1, :] = modes
    elif support == "cantilever":
        full[1:, :] = modes
    else:
        raise ValueError("unsupported beam type")
    return full


def plot_mode_shapes_and_curvature(
    support: str,
    model: PerturbationModel,
    x_crack: float,
    path: str | Path,
    *,
    mode_count: int = 4,
) -> None:
    cfg = model.cfg
    x = node_coordinates(cfg)
    modes = full_mode_shapes(support, model.modes[:, :mode_count], cfg)
    curvatures = nodal_curvatures(support, model.modes[:, :mode_count], cfg)
    figure, axes = plt.subplots(mode_count, 2, figsize=(10, 2.0 * mode_count), sharex=True)
    if mode_count == 1:
        axes = np.asarray([axes])
    for mode in range(mode_count):
        shape = modes[:, mode] / np.max(np.abs(modes[:, mode]))
        curvature = curvatures[:, mode] / np.max(np.abs(curvatures[:, mode]))
        axes[mode, 0].plot(x, shape, color="#1f77b4", lw=1.8)
        axes[mode, 0].axvline(x_crack, color="#d62728", ls="--", lw=1.0)
        axes[mode, 0].set_ylabel(f"$W_{mode + 1}/\\max|W|$")
        axes[mode, 0].grid(alpha=0.25)
        axes[mode, 1].plot(x, curvature, color="#2ca02c", lw=1.8)
        axes[mode, 1].axvline(x_crack, color="#d62728", ls="--", lw=1.0)
        axes[mode, 1].set_ylabel(f"$W_{mode + 1}''/\\max|W''|$")
        axes[mode, 1].grid(alpha=0.25)
    axes[0, 0].set_title("Форма моды")
    axes[0, 1].set_title("Кривизна")
    axes[-1, 0].set_xlabel("$x/L$")
    axes[-1, 1].set_xlabel("$x/L$")
    figure.suptitle(
        f"{support_title(support)}: формы и кривизна; трещина при $x_1/L={x_crack:.2f}$",
        y=1.0,
    )
    figure.tight_layout()
    _save(figure, path)


def plot_sensitivity_map(
    model: PerturbationModel,
    path: str | Path,
    *,
    x_values: np.ndarray | None = None,
    d: float = 0.2,
    mode_count: int = 6,
) -> None:
    cfg = model.cfg
    if x_values is None:
        x_values = np.linspace(cfg.x_min, cfg.x_max, 300)
    shifts = np.array(
        [
            model.relative_shifts(float(x_crack), d)[:mode_count]
            for x_crack in x_values
        ]
    )
    figure, axis = plt.subplots(figsize=(9, 4.8))
    for mode in range(mode_count):
        axis.plot(
            x_values,
            shifts[:, mode] * 100.0,
            label=f"мода {mode + 1}",
            lw=1.6,
        )
    axis.axhline(0.0, color="black", lw=0.8)
    axis.set_xlabel("положение трещины $x_1/L$")
    axis.set_ylabel("относительный сдвиг частоты [%]")
    axis.set_title(
        f"{support_title(model.support)}: чувствительность первого порядка, $d={d:.2f}$"
    )
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=9)
    figure.tight_layout()
    _save(figure, path)


def plot_stiffness_profile(
    support: str,
    cfg: BeamConfig,
    cases: list[dict],
    path: str | Path,
) -> None:
    """Plot true/reconstructed stiffness profiles for several cases."""

    x = node_coordinates(cfg)
    figure, axis = plt.subplots(figsize=(9, 4.8))
    for case in cases:
        x_crack = float(case["x"])
        d = float(case["d"])
        sigma = float(case.get("sigma", cfg.sigma))
        profile = np.exp(-0.5 * ((x - x_crack) / (sigma * cfg.length)) ** 2)
        stiffness = cfg.EI0 * (1.0 - d * profile)
        axis.plot(x, stiffness / cfg.EI0, label=case["label"], lw=1.7)
    axis.set_xlabel("$x/L$")
    axis.set_ylabel("$EI(x)/EI_0$")
    axis.set_title(f"{support_title(support)}: восстановленные профили жёсткости")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    _save(figure, path)


def plot_spectrum_convergence(
    results: dict[str, dict[str, np.ndarray]],
    path: str | Path,
    *,
    mode_count: int = 4,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    for support, data in results.items():
        h = np.asarray(data["h"])
        for mode in range(mode_count):
            axis.loglog(
                h,
                data["relative_error"][:, mode],
                "o-",
                label=f"{support_title(support, lower=True)}, мода {mode + 1}",
                lw=1.2,
                ms=4,
            )
    h_reference = np.logspace(np.log10(0.002), np.log10(0.03), 20)
    axis.loglog(h_reference, 5.0 * h_reference**2, "k--", label="$\\propto h^2$")
    axis.set_xlabel("шаг сетки $h/L$")
    axis.set_ylabel("относительная ошибка частоты")
    axis.set_title("Сходимость второго порядка к аналитическим частотам")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    _save(figure, path)


def plot_perturbation_validation(
    data: dict[str, dict],
    path: str | Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    for axis, (support, values) in zip(axes, data.items()):
        d = values["d"]
        first = values["full"][:, 0] * 100.0
        first_pred = values["perturbation"][:, 0] * 100.0
        second = values["full"][:, 1] * 100.0
        second_pred = values["perturbation"][:, 1] * 100.0
        axis.plot(d, first, "o", ms=4, label="полная модель, мода 1")
        axis.plot(d, first_pred, "-", lw=1.5, label="первый порядок, мода 1")
        axis.plot(d, second, "s", ms=4, label="полная модель, мода 2")
        axis.plot(d, second_pred, "--", lw=1.5, label="первый порядок, мода 2")
        axis.set_xlabel("снижение жёсткости $d$")
        axis.set_ylabel("относительный сдвиг частоты [%]")
        axis.set_title(support_title(support))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    _save(figure, path)


__all__ = [
    "full_mode_shapes",
    "plot_mode_shapes_and_curvature",
    "plot_perturbation_validation",
    "plot_sensitivity_map",
    "plot_spectrum_convergence",
    "plot_stiffness_profile",
    "support_title",
]
