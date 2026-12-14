"""Show how perturbation and full-model inversions degrade with crack depth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from beamcrack.metrics import symmetry_aware_position_error
from beamcrack.visualise import support_title


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions"))
    parser.add_argument("--output", type=Path, default=Path("results/error_vs_depth.json"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    return parser.parse_args()


def bin_statistics(
    prediction: np.ndarray,
    true_x: np.ndarray,
    true_d: np.ndarray,
    edges: np.ndarray,
    *,
    symmetry: bool,
) -> dict:
    if symmetry:
        position_error = symmetry_aware_position_error(prediction[:, 0], true_x)
    else:
        position_error = np.abs(prediction[:, 0] - true_x)
    d_error = prediction[:, 1] - true_d
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (true_d >= low) & (true_d < high)
        rows.append(
            {
                "d_low": float(low),
                "d_high": float(high),
                "count": int(mask.sum()),
                "mae_x": float(np.mean(position_error[mask]))
                if mask.any()
                else None,
                "mean_d_bias": float(np.mean(d_error[mask])) if mask.any() else None,
                "mae_d": float(np.mean(np.abs(d_error[mask]))) if mask.any() else None,
            }
        )
    return {
        "overall_mae_x": float(np.mean(position_error)),
        "overall_mae_d": float(np.mean(np.abs(d_error))),
        "bins": rows,
    }


def main() -> None:
    args = parse_args()
    edges = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.600001])
    report: dict = {}

    for support in ("simply_supported", "cantilever"):
        archive = np.load(args.predictions / f"predictions_{support}.npz")
        true_x = archive["true_x"]
        true_d = archive["true_d"]
        report[support] = {}
        for method, key in (
            ("knn", "knn"),
            ("mlp", "mlp"),
            ("mdn", "mdn_component"),
            ("gauss_newton_perturbation", "gauss_newton_perturbation"),
            ("gauss_newton_full", "gauss_newton_full"),
        ):
            prediction = archive[key]
            n = len(prediction)
            report[support][method] = bin_statistics(
                prediction,
                true_x[:n],
                true_d[:n],
                edges,
                symmetry=support == "simply_supported",
            )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    methods = [
        ("gauss_newton_perturbation", "GN по теории возмущений", "o-"),
        ("gauss_newton_full", "GN по полной модели", "s-"),
        ("mlp", "MLP", "^-"),
        ("mdn", "MDN", "d-"),
    ]
    for column, support in enumerate(("simply_supported", "cantilever")):
        for method, label, style in methods:
            rows = report[support][method]["bins"]
            centers = [
                0.5 * (row["d_low"] + row["d_high"]) for row in rows
            ]
            axes[0, column].plot(
                centers,
                [row["mae_x"] for row in rows],
                style,
                label=label,
                lw=1.4,
                ms=4,
            )
            axes[1, column].plot(
                centers,
                [row["mean_d_bias"] for row in rows],
                style,
                label=label,
                lw=1.4,
                ms=4,
            )
        axes[0, column].set_title(support_title(support))
        axes[0, column].set_ylabel(
            "ошибка x (сим.)" if support == "simply_supported" else "ошибка x"
        )
        axes[1, column].set_ylabel("среднее смещение d")
        for row in range(2):
            axes[row, column].set_xlabel("истинное снижение жёсткости d")
            axes[row, column].grid(alpha=0.25)
            axes[row, column].legend(fontsize=7)
    figure.suptitle("Ошибка в зависимости от истинного снижения жёсткости")
    figure.tight_layout()
    args.figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figures / "error_vs_depth.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
