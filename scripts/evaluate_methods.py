"""Evaluate classical, MLP and MDN inversions on held-out test beams."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from beamcrack.classical import (
    FullModelInverse,
    KNNRegressor,
    PerturbationInverse,
    default_initial_points,
)
from beamcrack.config import BeamConfig, SUPPORTED_BEAMS
from beamcrack.dataset import load_dataset, split_indices
from beamcrack.mdn import load_mdn, predict_mdn
from beamcrack.metrics import (
    error_summary,
    mixture_coverage,
    mixture_nll,
    mixture_point_estimate,
    symmetry_aware_position_error,
)
from beamcrack.mlp import load_mlp, predict_mlp
from beamcrack.perturbation import build_perturbation_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supports", nargs="+", choices=SUPPORTED_BEAMS, default=list(SUPPORTED_BEAMS))
    parser.add_argument("--data-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--model-dir", type=Path, default=Path("results/models"))
    parser.add_argument("--training-metrics", type=Path, default=Path("results/model_training.json"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    parser.add_argument("--prediction-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--skip-full-gn", action="store_true")
    parser.add_argument(
        "--full-gn-limit",
        type=int,
        default=300,
        help="number of test beams for the expensive full-model Gauss-Newton (0 = all)",
    )
    parser.add_argument("--knn-k", type=int, nargs="+", default=[1, 3, 5, 10, 20, 40])
    return parser.parse_args()


def best_record(records: list[dict], key: str) -> dict:
    return min(records, key=lambda record: record[key])


def main() -> None:
    args = parse_args()
    args.prediction_dir.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    training = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    cfg = BeamConfig()
    evaluation: dict = {}

    for support in args.supports:
        data = load_dataset(args.data_dir / f"b1_{support}.npz")
        split = split_indices(len(data["x"]), seed=cfg.seed)
        inputs = data["shifts"]
        targets = np.column_stack([data["x"], data["d"]])
        clean_inputs = data["shifts_clean"]
        train, validation, test = (split[key] for key in ("train", "validation", "test"))

        result = {"support": support, "test_count": len(test)}
        predictions_to_save = {
            "test_indices": test,
            "true_x": targets[test, 0],
            "true_d": targets[test, 1],
            "noise": data["noise"][test],
        }

        # --- KNN, with k selected on validation data ---
        knn_candidates = []
        for k in args.knn_k:
            model = KNNRegressor(k).fit(inputs[train], targets[train])
            validation_prediction = model.predict(inputs[validation])
            validation_metrics = error_summary(
                validation_prediction,
                targets[validation],
                predicted_x=validation_prediction[:, 0],
                true_x=targets[validation, 0],
            )
            score = validation_metrics["mae_x_symmetry"] + validation_metrics["mae_d"]
            knn_candidates.append((score, k, model))
        _, best_k, knn = min(knn_candidates, key=lambda item: item[0])
        start = time.perf_counter()
        knn_prediction = knn.predict(inputs[test])
        knn_time = (time.perf_counter() - start) / len(test)
        knn_metrics = error_summary(
            knn_prediction,
            targets[test],
            predicted_x=knn_prediction[:, 0],
            true_x=targets[test, 0],
        )
        knn_metrics.update(k=best_k, seconds_per_prediction=knn_time)
        result["knn"] = knn_metrics
        predictions_to_save["knn"] = knn_prediction
        print(f"{support}: KNN k={best_k}", flush=True)

        # --- classical Gauss-Newton, perturbation model ---
        perturbation_model = build_perturbation_model(
            support, cfg, count=cfg.k_modes, method="numpy"
        )
        perturbation_inverse = PerturbationInverse(
            perturbation_model, cfg, mode_count=cfg.k_modes
        )
        starts = default_initial_points(cfg)
        perturbation_predictions = np.empty((len(test), 2))
        start = time.perf_counter()
        for row, index in enumerate(test):
            fit = perturbation_inverse.fit(inputs[index], starts)
            perturbation_predictions[row] = fit["parameters"]
        perturbation_time = (time.perf_counter() - start) / len(test)
        perturbation_metrics = error_summary(
            perturbation_predictions,
            targets[test],
            predicted_x=perturbation_predictions[:, 0],
            true_x=targets[test, 0],
        )
        perturbation_metrics["seconds_per_prediction"] = perturbation_time
        result["gauss_newton_perturbation"] = perturbation_metrics
        predictions_to_save["gauss_newton_perturbation"] = perturbation_predictions
        print(f"{support}: perturbation GN", flush=True)

        # --- full-model Gauss-Newton with four starting points ---
        if not args.skip_full_gn:
            full_inverse = FullModelInverse(support, cfg, mode_count=cfg.k_modes)
            limit = len(test) if args.full_gn_limit <= 0 else min(args.full_gn_limit, len(test))
            full_predictions = np.empty((limit, 2))
            start = time.perf_counter()
            for row in range(limit):
                index = test[row]
                starts = [
                    perturbation_predictions[row],
                    np.array([0.25, 0.35]),
                    np.array([0.50, 0.35]),
                    np.array([0.75, 0.35]),
                ]
                fit = full_inverse.fit(
                    inputs[index],
                    starts,
                    finite_difference_steps=np.array([2e-5, 2e-5]),
                )
                full_predictions[row] = fit["parameters"]
            full_time = (time.perf_counter() - start) / max(limit, 1)
            full_metrics = error_summary(
                full_predictions,
                targets[test[:limit]],
                predicted_x=full_predictions[:, 0],
                true_x=targets[test[:limit], 0],
            )
            full_metrics["seconds_per_prediction"] = full_time
            full_metrics["samples"] = limit
            result["gauss_newton_full"] = full_metrics
            predictions_to_save["gauss_newton_full"] = full_predictions
            print(f"{support}: full GN on {limit} beams", flush=True)

        # --- best MLP and MDN seeds according to validation metrics ---
        for model_name, validation_key in (("mlp", "validation_mse"), ("mdn", "validation_nll")):
            record = best_record(training[support][model_name], validation_key)
            model_path = Path(record["path"])
            if model_name == "mlp":
                model = load_mlp(str(model_path))
                start = time.perf_counter()
                prediction = predict_mlp(model, inputs[test])
                inference_time = (time.perf_counter() - start) / len(test)
                metrics = error_summary(
                    prediction,
                    targets[test],
                    predicted_x=prediction[:, 0],
                    true_x=targets[test, 0],
                )
                metrics["seconds_per_prediction"] = inference_time
                metrics["seed"] = record["seed"]
                metrics["model_path"] = str(model_path)
                result[model_name] = metrics
                predictions_to_save[model_name] = prediction
            else:
                model = load_mdn(str(model_path))
                start = time.perf_counter()
                weights, means, stds = predict_mdn(model, inputs[test])
                inference_time = (time.perf_counter() - start) / len(test)
                point = mixture_point_estimate(weights, means)
                metrics = error_summary(
                    point,
                    targets[test],
                    predicted_x=point[:, 0],
                    true_x=targets[test, 0],
                )
                metrics.update(
                    seconds_per_prediction=inference_time,
                    seed=record["seed"],
                    model_path=str(model_path),
                    nll=mixture_nll(weights, means, stds, targets[test]),
                    coverage_x_90=mixture_coverage(
                        weights, means[:, :, 0], stds[:, :, 0], targets[test, 0]
                    ),
                    coverage_d_90=mixture_coverage(
                        weights, means[:, :, 1], stds[:, :, 1], targets[test, 1]
                    ),
                )
                result[model_name] = metrics
                # The point component is the highest-weight component.
                predictions_to_save[f"{model_name}_component"] = point
                predictions_to_save[f"{model_name}_weights"] = weights
                predictions_to_save[f"{model_name}_means"] = means
                predictions_to_save[f"{model_name}_stds"] = stds
            print(f"{support}: {model_name}", flush=True)

        # --- figures: MLP and MDN x predictions on the simply supported beam ---
        if support == "simply_supported":
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            test_true_x = targets[test, 0]
            figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
            axes[0].scatter(
                test_true_x,
                predictions_to_save["mlp"][:, 0],
                s=5,
                alpha=0.25,
                color="#1f77b4",
                rasterized=True,
            )
            axes[1].scatter(
                test_true_x,
                predictions_to_save["mdn_component"][:, 0],
                s=5,
                alpha=0.25,
                color="#d62728",
                rasterized=True,
            )
            for axis, title in zip(
                axes,
                (
                    "MLP (MSE)",
                    "MDN (компонента с наибольшим весом)",
                ),
            ):
                axis.plot([0, 1], [0, 1], "k--", lw=1, label="истинное $x_1$")
                axis.plot([0, 1], [1, 0], "k:", lw=1, label="зеркальное $L-x_1$")
                axis.set_title(title)
                axis.set_xlabel("истинное положение трещины $x_1/L$")
                axis.set_ylabel("предсказанное положение $\\hat x_1/L$")
                axis.grid(alpha=0.25)
                axis.legend(fontsize=8)
            figure.suptitle("Шарнирно опёртая балка: зеркальная неоднозначность предсказаний")
            figure.tight_layout()
            figure.savefig(args.figures / "mlp_mdn_predictions.png", dpi=200, bbox_inches="tight")
            plt.close(figure)

        np.savez_compressed(
            args.prediction_dir / f"predictions_{support}.npz", **predictions_to_save
        )
        evaluation[support] = result

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
