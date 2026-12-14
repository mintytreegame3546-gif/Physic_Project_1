"""Create comparison figures from the saved experiment JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    return parser.parse_args()


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=0))


def x_metric(support: str, record: dict) -> float:
    if support == "simply_supported":
        return record.get("mae_x_symmetry", np.nan)
    return record.get("mae_x", np.nan)


def main() -> None:
    args = parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    evaluation = json.loads((args.results / "evaluation.json").read_text(encoding="utf-8"))
    supports = list(evaluation.keys())
    methods = [
        ("knn", "KNN"),
        ("gauss_newton_perturbation", "GN теор."),
        ("gauss_newton_full", "GN полн."),
        ("mlp", "MLP"),
        ("mdn", "MDN"),
    ]

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))
    x = np.arange(len(methods))
    for row, support in enumerate(supports):
        labels = [label for _, label in methods]
        values_x = [
            x_metric(support, evaluation[support].get(key, {}))
            for key, _ in methods
        ]
        values_d = [
            evaluation[support].get(key, {}).get("mae_d", np.nan)
            for key, _ in methods
        ]
        axes[row, 0].bar(x, values_x, color=colors)
        axes[row, 0].set_xticks(x, labels, rotation=30)
        support_label = (
            "Шарнирно опёртая балка" if support == "simply_supported" else "Консольная балка"
        )
        axes[row, 0].set_ylabel(
            "ошибка x (сим.)" if support == "simply_supported" else "ошибка x"
        )
        axes[row, 0].set_title(f"{support_label}: положение")
        axes[row, 1].bar(x, values_d, color=colors)
        axes[row, 1].set_xticks(x, labels, rotation=30)
        axes[row, 1].set_ylabel("ошибка d")
        axes[row, 1].set_title(f"{support_label}: потеря жёсткости")
        for column in range(2):
            axes[row, column].grid(axis="y", alpha=0.25)
    figure.suptitle("Точность методов восстановления на отложенной выборке")
    figure.tight_layout()
    figure.savefig(args.figures / "method_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for support in supports:
        for key, label, marker in (
            ("knn", "KNN", "o"),
            ("gauss_newton_perturbation", "GN теор.", "s"),
            ("gauss_newton_full", "GN полн.", "D"),
            ("mlp", "MLP", "^"),
            ("mdn", "MDN", "v"),
        ):
            metrics = evaluation[support].get(key)
            if metrics and "seconds_per_prediction" in metrics:
                axes[0].scatter(
                    metrics["seconds_per_prediction"],
                    x_metric(support, metrics),
                    s=60,
                    marker=marker,
                    label=(
                        ("шарнирно опёртая" if support == "simply_supported" else "консольная")
                        + f" {label}"
                    ),
                )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("время предсказания на балку [с]")
    axes[0].set_ylabel("ошибка x")
    axes[0].set_title("Точность и время предсказания")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7, ncol=2)

    positions = np.arange(len(supports))
    width = 0.35
    for offset, (key, label) in enumerate(
        (("coverage_x_90", "x"), ("coverage_d_90", "d"))
    ):
        values = []
        for support in supports:
            metrics = evaluation[support].get("mdn", {})
            values.append(metrics.get(key, np.nan))
        axes[1].bar(
            positions + (offset - 0.5) * width,
            values,
            width=width,
            label=label,
        )
    axes[1].set_xticks(
        positions,
        [
            "Шарнирно опёртая" if support == "simply_supported" else "Консольная"
            for support in supports
        ],
    )
    axes[1].legend(fontsize=8)
    axes[1].set_ylabel("эмпирическое покрытие")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Покрытие маргинальных 90%-х интервалов MDN")
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.figures / "method_cost_coverage.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    mdn_path = args.results / "mdn_study.json"
    if mdn_path.exists():
        mdn = json.loads(mdn_path.read_text(encoding="utf-8"))
        figure, axes = plt.subplots(2, 2, figsize=(13, 8))
        for column, support in enumerate(supports):
            configs = sorted(
                {
                    (
                        item["optimizer"],
                        item["schedule"],
                        item["lr"],
                    )
                    for item in mdn[support].get("optimizers", [])
                }
            )
            positions = np.arange(len(configs))
            for offset, seed in enumerate(sorted({item["seed"] for item in mdn[support]["optimizers"]})):
                values = []
                for optimizer, schedule, lr in configs:
                    matches = [
                        item["nll"]
                        for item in mdn[support]["optimizers"]
                        if item["optimizer"] == optimizer
                        and item["schedule"] == schedule
                        and item["lr"] == lr
                        and item["seed"] == seed
                    ]
                    values.append(matches[0] if matches else np.nan)
                axes[0, column].scatter(
                    positions + (offset - 1) * 0.08,
                    values,
                    s=25,
                            label=f"запуск {seed}",
                )
            means = []
            stds = []
            for optimizer, schedule, lr in configs:
                values = [
                    item["nll"]
                    for item in mdn[support]["optimizers"]
                    if item["optimizer"] == optimizer
                    and item["schedule"] == schedule
                    and item["lr"] == lr
                ]
                mean, std = mean_std(values)
                means.append(mean)
                stds.append(std)
            axes[0, column].errorbar(
                positions, means, yerr=stds, fmt="ko", capsize=3, ms=5
            )
            axes[0, column].set_xticks(
                positions,
                [
                    {
                        "sgd_momentum": "SGD с мом.",
                        "adam": "Adam",
                        "adamw": "AdamW",
                    }[opt]
                    + "\n"
                    + {"constant": "пост.", "step": "ступ."}[schedule]
                    for opt, schedule, _ in configs
                ],
                fontsize=8,
            )
            axes[0, column].set_ylabel("NLL на тесте")
            axes[0, column].set_title(
                "Шарнирно опёртая балка" if support == "simply_supported" else "Консольная балка"
            )
            axes[0, column].grid(alpha=0.25)

            components = sorted(
                {item["n_components"] for item in mdn[support].get("components", [])}
            )
            for components_value in components:
                values = [
                    item["nll"]
                    for item in mdn[support]["components"]
                    if item["n_components"] == components_value
                ]
                mean, std = mean_std(values)
                axes[1, column].errorbar(
                    components_value,
                    mean,
                    yerr=std,
                    fmt="o",
                    capsize=3,
                    label=f"$C={components_value}$",
                )
            axes[1, column].set_xlabel("число компонент смеси")
            axes[1, column].set_ylabel("NLL на тесте")
            axes[1, column].set_xticks(components)
            axes[1, column].grid(alpha=0.25)
            axes[1, column].set_title(
                ("Шарнирно опёртая" if support == "simply_supported" else "Консольная")
                + " балка: размер смеси"
            )
        figure.suptitle("Исследование оптимизации и размера смеси MDN (среднее ± std по запускам)")
        figure.tight_layout()
        figure.savefig(args.figures / "mdn_study.png", dpi=200, bbox_inches="tight")
        plt.close(figure)

    mismatch_path = args.results / "mismatch_study.json"
    if mismatch_path.exists():
        mismatch = json.loads(mismatch_path.read_text(encoding="utf-8"))
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        conditions = list(next(iter(mismatch.values())).keys())
        positions = np.arange(len(conditions))
        width = 0.25
        for offset, method in enumerate(("knn", "mlp", "mdn")):
            values = [
                np.mean(
                    [
                        x_metric(support, mismatch[support][condition][method])
                        for support in supports
                    ]
                )
                for condition in conditions
            ]
            axes[0].bar(positions + (offset - 1) * width, values, width=width, label=method.upper())
            values_d = [
                np.mean(
                    [
                        mismatch[support][condition][method]["mae_d"]
                        for support in supports
                    ]
                )
                for condition in conditions
            ]
            axes[1].bar(positions + (offset - 1) * width, values_d, width=width, label=method.upper())
        for axis, title, ylabel in (
            (axes[0], "Ошибка положения при несоответствии модели", "ошибка x"),
            (axes[1], "Ошибка жёсткости при несоответствии модели", "ошибка d"),
        ):
            labels = {
                "gaussian_0.01": "гаусс, σ=0.01L",
                "gaussian_0.04": "гаусс, σ=0.04L",
                "rectangle_0.04": "прямоугольник, 0.04L",
            }
            axis.set_xticks(positions, [labels.get(condition, condition) for condition in conditions], rotation=15)
            axis.set_ylabel(ylabel)
            axis.set_title(title)
            axis.grid(axis="y", alpha=0.25)
            axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(args.figures / "model_mismatch.png", dpi=200, bbox_inches="tight")
        plt.close(figure)


if __name__ == "__main__":
    main()
