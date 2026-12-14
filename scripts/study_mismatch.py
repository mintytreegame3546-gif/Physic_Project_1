"""Test neural and classical predictors on a different defect shape."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from beamcrack.classical import KNNRegressor
from beamcrack.config import BeamConfig, SUPPORTED_BEAMS
from beamcrack.dataset import load_dataset, make_dataset, split_indices
from beamcrack.mdn import load_mdn, predict_mdn
from beamcrack.metrics import error_summary, mixture_nll, mixture_point_estimate
from beamcrack.mlp import load_mlp, predict_mlp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supports", nargs="+", choices=SUPPORTED_BEAMS, default=list(SUPPORTED_BEAMS))
    parser.add_argument("--data-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--training-metrics", type=Path, default=Path("results/model_training.json"))
    parser.add_argument("--evaluation", type=Path, default=Path("results/evaluation.json"))
    parser.add_argument("--output", type=Path, default=Path("results/mismatch_study.json"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--size", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = BeamConfig()
    training = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    records: dict = {}

    conditions = [
        ("gaussian_0.01", BeamConfig(sigma=0.01), "gaussian", None),
        ("gaussian_0.04", BeamConfig(sigma=0.04), "gaussian", None),
        ("rectangle_0.04", base_config, "rectangle", 0.04),
    ]

    for support in args.supports:
        normal = load_dataset(args.data_dir / f"b1_{support}.npz")
        split = split_indices(len(normal["x"]), seed=base_config.seed)
        train = split["train"]
        targets_train = np.column_stack([normal["x"], normal["d"]])
        knn = KNNRegressor(int(evaluation[support]["knn"]["k"])).fit(
            normal["shifts"][train], targets_train[train]
        )
        mlp_record = min(
            training[support]["mlp"], key=lambda item: item["validation_mse"]
        )
        mdn_record = min(
            training[support]["mdn"], key=lambda item: item["validation_nll"]
        )
        mlp = load_mlp(mlp_record["path"])
        mdn = load_mdn(mdn_record["path"])

        records[support] = {}
        for condition_index, (name, cfg, profile, width) in enumerate(conditions):
            data = make_dataset(
                support,
                cfg,
                size=args.size,
                seed=base_config.seed + 9000 + condition_index,
                noise=True,
                profile=profile,
                width=width,
                progress_every=0,
            )
            targets = np.column_stack([data["x"], data["d"]])
            measured = data["shifts"]
            predictions = {
                "knn": knn.predict(measured),
                "mlp": predict_mlp(mlp, measured),
            }
            weights, means, stds = predict_mdn(mdn, measured)
            predictions["mdn"] = mixture_point_estimate(weights, means)
            condition_metrics = {"size": len(targets)}
            for method, prediction in predictions.items():
                metrics = error_summary(
                    prediction,
                    targets,
                    predicted_x=prediction[:, 0],
                    true_x=targets[:, 0],
                )
                condition_metrics[method] = metrics
            condition_metrics["mdn"]["nll"] = mixture_nll(
                weights, means, stds, targets
            )
            records[support][name] = condition_metrics
            print(f"{support}: {name}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
