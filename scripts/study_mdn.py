"""Study MDN optimisers, learning-rate schedules and mixture sizes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from beamcrack.config import BeamConfig, SUPPORTED_BEAMS
from beamcrack.dataset import load_dataset, split_indices
from beamcrack.mdn import fit_mdn, predict_mdn
from beamcrack.metrics import (
    error_summary,
    mixture_nll,
    mixture_point_estimate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supports", nargs="+", choices=SUPPORTED_BEAMS, default=list(SUPPORTED_BEAMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--data-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--output", type=Path, default=Path("results/mdn_study.json"))
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--stage", choices=("optimizers", "components", "both"), default="both")
    return parser.parse_args()


def evaluate(result, inputs, targets) -> dict:
    weights, means, stds = predict_mdn(result, inputs)
    point = mixture_point_estimate(weights, means)
    metrics = error_summary(
        point, targets, predicted_x=point[:, 0], true_x=targets[:, 0]
    )
    mean_weights = weights.mean(axis=0)
    entropy = -np.sum(mean_weights * np.log(np.clip(mean_weights, 1e-300, 1.0)))
    metrics.update(
        nll=mixture_nll(weights, means, stds, targets),
        effective_components=float(np.exp(entropy)),
        min_mean_weight=float(mean_weights.min()),
        mean_min_std_x=float(np.mean(stds[:, :, 0].min(axis=1))),
    )
    return metrics


def main() -> None:
    args = parse_args()
    cfg = BeamConfig()
    records: dict = {}

    for support in args.supports:
        data = load_dataset(args.data_dir / f"b1_{support}.npz")
        split = split_indices(len(data["x"]), seed=cfg.seed)
        inputs = data["shifts"]
        targets = np.column_stack([data["x"], data["d"]])
        train, validation, test = (split[key] for key in ("train", "validation", "test"))
        records[support] = {}

        if args.stage in {"optimizers", "both"}:
            records[support]["optimizers"] = []
            configurations = [
                ("sgd_momentum", "constant", 1e-2),
                ("sgd_momentum", "step", 1e-2),
                ("adam", "constant", 1e-3),
                ("adam", "step", 1e-3),
                ("adamw", "constant", 1e-3),
                ("adamw", "step", 1e-3),
            ]
            for optimizer, schedule, lr in configurations:
                for seed in args.seeds:
                    start = time.perf_counter()
                    result = fit_mdn(
                        inputs[train],
                        targets[train],
                        inputs[validation],
                        targets[validation],
                        n_components=2,
                        hidden_sizes=(64,),
                        epochs=args.epochs,
                        lr=lr,
                        optimizer=optimizer,
                        weight_decay=1e-4 if optimizer == "adamw" else 0.0,
                        schedule=schedule,
                        patience=args.patience,
                        seed=seed,
                    )
                    metrics = evaluate(result, inputs[test], targets[test])
                    metrics.update(
                        optimizer=optimizer,
                        schedule=schedule,
                        lr=lr,
                        seed=seed,
                        best_epoch=result.best_epoch,
                        validation_nll=min(
                            item["validation_nll"] for item in result.history
                        ),
                        seconds=time.perf_counter() - start,
                    )
                    records[support]["optimizers"].append(metrics)
                    print(
                        f"{support} {optimizer} {schedule} seed={seed} "
                        f"nll={metrics['nll']:.4f}",
                        flush=True,
                    )

        if args.stage in {"components", "both"}:
            records[support]["components"] = []
            for components in (1, 2, 4):
                for seed in args.seeds:
                    start = time.perf_counter()
                    result = fit_mdn(
                        inputs[train],
                        targets[train],
                        inputs[validation],
                        targets[validation],
                        n_components=components,
                        hidden_sizes=(64,),
                        epochs=args.epochs,
                        lr=1e-3,
                        optimizer="adam",
                        schedule="constant",
                        patience=args.patience,
                        seed=seed,
                    )
                    metrics = evaluate(result, inputs[test], targets[test])
                    metrics.update(
                        n_components=components,
                        seed=seed,
                        best_epoch=result.best_epoch,
                        validation_nll=min(
                            item["validation_nll"] for item in result.history
                        ),
                        seconds=time.perf_counter() - start,
                    )
                    records[support]["components"].append(metrics)
                    print(
                        f"{support} components={components} seed={seed} "
                        f"nll={metrics['nll']:.4f}",
                        flush=True,
                    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
