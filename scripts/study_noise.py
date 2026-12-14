"""Measure how classical and neural inversions degrade with frequency noise."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from beamcrack.classical import (
    KNNRegressor,
    PerturbationInverse,
    default_initial_points,
)
from beamcrack.config import BeamConfig, SUPPORTED_BEAMS
from beamcrack.dataset import load_dataset, split_indices
from beamcrack.mdn import load_mdn, predict_mdn
from beamcrack.metrics import (
    error_summary,
    mixture_point_estimate,
)
from beamcrack.mlp import load_mlp, predict_mlp
from beamcrack.perturbation import build_perturbation_model
from beamcrack.visualise import support_title


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supports", nargs="+", choices=SUPPORTED_BEAMS, default=list(SUPPORTED_BEAMS))
    parser.add_argument("--data-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--model-dir", type=Path, default=Path("results/models"))
    parser.add_argument("--training-metrics", type=Path, default=Path("results/model_training.json"))
    parser.add_argument("--evaluation", type=Path, default=Path("results/evaluation.json"))
    parser.add_argument("--output", type=Path, default=Path("results/noise_study.json"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--gn-limit", type=int, default=120)
    parser.add_argument("--test-limit", type=int, default=1500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BeamConfig()
    training = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    levels = np.array([0.0, 0.0005, 0.001, 0.002, 0.005])
    records: dict = {}

    for support in args.supports:
        data = load_dataset(args.data_dir / f"b1_{support}.npz")
        split = split_indices(len(data["x"]), seed=cfg.seed)
        inputs = data["shifts"]
        shifts_clean = data["shifts_clean"]
        targets = np.column_stack([data["x"], data["d"]])
        train, validation, test = (split[key] for key in ("train", "validation", "test"))
        test = test[: args.test_limit]

        knn = KNNRegressor(int(evaluation[support]["knn"]["k"])).fit(
            inputs[train], targets[train]
        )
        mlp_record = min(
            training[support]["mlp"], key=lambda item: item["validation_mse"]
        )
        mdn_record = min(
            training[support]["mdn"], key=lambda item: item["validation_nll"]
        )
        mlp = load_mlp(mlp_record["path"])
        mdn = load_mdn(mdn_record["path"])
        perturbation = build_perturbation_model(support, cfg, count=cfg.k_modes)
        perturbation_inverse = PerturbationInverse(
            perturbation, cfg, mode_count=cfg.k_modes
        )
        starts = default_initial_points(cfg)

        support_records = {
            "noise_levels": levels.tolist(),
            "methods": {name: [] for name in ("knn", "mlp", "mdn", "gauss_newton_perturbation")},
        }
        for level in levels:
            rng = np.random.default_rng(cfg.seed + 7000 + int(level * 1e6))
            if level == 0.0:
                measured = shifts_clean[test]
            else:
                epsilon = rng.standard_normal(shifts_clean[test].shape) * level
                measured = (1.0 + shifts_clean[test]) * (1.0 + epsilon) - 1.0

            knn_prediction = knn.predict(measured)
            mlp_prediction = predict_mlp(mlp, measured)
            weights, means, stds = predict_mdn(mdn, measured)
            mdn_prediction = mixture_point_estimate(weights, means)

            for name, prediction in (
                ("knn", knn_prediction),
                ("mlp", mlp_prediction),
                ("mdn", mdn_prediction),
            ):
                metrics = error_summary(
                    prediction,
                    targets[test],
                    predicted_x=prediction[:, 0],
                    true_x=targets[test, 0],
                )
                metrics["noise_level"] = float(level)
                support_records["methods"][name].append(metrics)

            limit = min(args.gn_limit, len(test))
            start = time.perf_counter()
            gn_predictions = np.empty((limit, 2))
            for row in range(limit):
                fit = perturbation_inverse.fit(measured[row], starts)
                gn_predictions[row] = fit["parameters"]
            gn_metrics = error_summary(
                gn_predictions,
                targets[test[:limit]],
                predicted_x=gn_predictions[:, 0],
                true_x=targets[test[:limit], 0],
            )
            gn_metrics["noise_level"] = float(level)
            gn_metrics["seconds_per_prediction"] = (time.perf_counter() - start) / limit
            support_records["methods"]["gauss_newton_perturbation"].append(gn_metrics)
            print(f"{support}: noise {level * 100:.2f}%", flush=True)

        records[support] = support_records

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        method_labels = {
            "knn": "kNN",
            "mlp": "MLP",
            "mdn": "MDN",
            "gauss_newton_perturbation": "GN по теории возмущений",
        }
        for name in ("knn", "mlp", "mdn", "gauss_newton_perturbation"):
            x_key = "mae_x_symmetry" if support == "simply_supported" else "mae_x"
            values_x = [item[x_key] for item in support_records["methods"][name]]
            values_d = [item["mae_d"] for item in support_records["methods"][name]]
            axes[0].plot(
                levels * 100, values_x, "o-", label=method_labels[name], lw=1.5
            )
            axes[1].plot(
                levels * 100, values_d, "o-", label=method_labels[name], lw=1.5
            )
        axes[0].set_ylabel(
            "ошибка положения (сим.)"
            if support == "simply_supported"
            else "ошибка положения"
        )
        axes[1].set_ylabel("ошибка снижения жёсткости")
        for axis in axes:
            axis.set_xlabel("шум частоты [%]")
            axis.set_title(support_title(support))
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
        figure.tight_layout()
        args.figures.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.figures / f"noise_study_{support}.png", dpi=200, bbox_inches="tight")
        plt.close(figure)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
