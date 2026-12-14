"""Train MLP and MDN regressors for the B1 data sets."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from beamcrack.config import BeamConfig, SUPPORTED_BEAMS
from beamcrack.dataset import load_dataset, split_indices
from beamcrack.mdn import fit_mdn, predict_mdn, save_mdn
from beamcrack.metrics import mixture_nll, mixture_point_estimate
from beamcrack.mlp import fit_mlp, predict_mlp, save_mlp
from beamcrack.metrics import error_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supports", nargs="+", choices=SUPPORTED_BEAMS, default=list(SUPPORTED_BEAMS))
    parser.add_argument("--models", nargs="+", choices=("mlp", "mdn"), default=["mlp", "mdn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--data-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--model-dir", type=Path, default=Path("results/models"))
    parser.add_argument("--metrics", type=Path, default=Path("results/model_training.json"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--mlp-hidden", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--mdn-hidden", type=int, nargs="+", default=[64])
    parser.add_argument("--mdn-components", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    cfg = BeamConfig()
    records: dict = {}

    for support in args.supports:
        data = load_dataset(args.data_dir / f"b1_{support}.npz")
        split = split_indices(len(data["x"]), seed=cfg.seed)
        inputs = data["shifts"]
        targets = np.column_stack([data["x"], data["d"]])
        train, validation, test = (split[key] for key in ("train", "validation", "test"))

        records[support] = {}
        for model_name in args.models:
            records[support][model_name] = []
            for seed in args.seeds:
                start = time.perf_counter()
                if model_name == "mlp":
                    result = fit_mlp(
                        inputs[train],
                        targets[train],
                        inputs[validation],
                        targets[validation],
                        hidden_sizes=tuple(args.mlp_hidden),
                        epochs=args.epochs,
                        lr=args.lr,
                        patience=args.patience,
                        seed=seed,
                    )
                    path = args.model_dir / f"mlp_{support}_seed{seed}.npz"
                    save_mlp(result, str(path))
                    prediction = predict_mlp(result, inputs[test])
                    validation_loss = min(
                        item["validation_mse"] for item in result.history
                    )
                    metrics = error_summary(
                        prediction,
                        targets[test],
                        predicted_x=prediction[:, 0],
                        true_x=targets[test, 0],
                    )
                    metrics["validation_mse"] = float(validation_loss)
                else:
                    result = fit_mdn(
                        inputs[train],
                        targets[train],
                        inputs[validation],
                        targets[validation],
                        n_components=args.mdn_components,
                        hidden_sizes=tuple(args.mdn_hidden),
                        epochs=args.epochs,
                        lr=args.lr,
                        patience=args.patience,
                        seed=seed,
                    )
                    path = args.model_dir / f"mdn_{support}_seed{seed}.npz"
                    save_mdn(result, str(path))
                    weights, means, stds = predict_mdn(result, inputs[test])
                    point = mixture_point_estimate(weights, means)
                    metrics = error_summary(
                        point,
                        targets[test],
                        predicted_x=point[:, 0],
                        true_x=targets[test, 0],
                    )
                    metrics["validation_nll"] = float(
                        min(item["validation_nll"] for item in result.history)
                    )
                    metrics["test_nll"] = mixture_nll(
                        weights, means, stds, targets[test]
                    )
                metrics["train_seconds"] = time.perf_counter() - start
                metrics["path"] = str(path)
                metrics["seed"] = seed
                records[support][model_name].append(metrics)
                print(
                    f"{support} {model_name} seed={seed} "
                    f"mae_x={metrics['mae_x']:.4f} "
                    f"mae_d={metrics['mae_d']:.4f} "
                    f"time={metrics['train_seconds']:.2f}s",
                    flush=True,
                )

    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"saved {args.metrics}")


if __name__ == "__main__":
    main()
