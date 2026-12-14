"""Reconstruct the stiffness profile for one beam at several noise levels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from beamcrack.beam import cracked_modes, node_coordinates
from beamcrack.config import BeamConfig
from beamcrack.mdn import load_mdn, predict_mdn
from beamcrack.metrics import mixture_point_estimate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-metrics", type=Path, default=Path("results/model_training.json"))
    parser.add_argument("--output", type=Path, default=Path("results/stiffness_reconstruction.json"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--support", default="cantilever")
    parser.add_argument("--x-crack", type=float, default=0.3)
    parser.add_argument("--d", type=float, default=0.35)
    parser.add_argument("--repeats", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BeamConfig()
    training = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    record = min(
        training[args.support]["mdn"], key=lambda item: item["validation_nll"]
    )
    model = load_mdn(record["path"])
    baseline = cracked_modes(
        args.support, args.x_crack, 0.0, cfg, count=cfg.k_modes
    )
    frequencies = cracked_modes(
        args.support, args.x_crack, args.d, cfg, count=cfg.k_modes
    )
    clean = frequencies / baseline - 1.0
    noise_levels = [0.0, 0.0005, 0.001, 0.002, 0.005]
    x = node_coordinates(cfg)
    truth_profile = cfg.EI0 * (
        1.0
        - args.d
        * np.exp(
            -0.5 * ((x - args.x_crack) / cfg.sigma_absolute) ** 2
        )
    )

    report = {
        "support": args.support,
        "x_crack": args.x_crack,
        "d": args.d,
        "levels": [],
    }
    reconstructed = {}
    for level_index, level in enumerate(noise_levels):
        rng = np.random.default_rng(cfg.seed + 12345 + level_index)
        estimates = []
        profiles = []
        for _ in range(args.repeats):
            if level == 0.0:
                measured = clean
            else:
                epsilon = rng.standard_normal(cfg.k_modes) * level
                measured = (1.0 + clean) * (1.0 + epsilon) - 1.0
            weights, means, _ = predict_mdn(model, measured[None, :])
            estimate = mixture_point_estimate(weights, means)[0]
            estimates.append(estimate)
            profile = cfg.EI0 * (
                1.0
                - estimate[1]
                * np.exp(
                    -0.5 * ((x - estimate[0]) / cfg.sigma_absolute) ** 2
                )
            )
            profiles.append(profile)
        estimates = np.asarray(estimates)
        profiles = np.asarray(profiles)
        reconstructed[level] = profiles
        report["levels"].append(
            {
                "noise": level,
                "median_x": float(np.median(estimates[:, 0])),
                "median_d": float(np.median(estimates[:, 1])),
                "std_x": float(np.std(estimates[:, 0])),
                "std_d": float(np.std(estimates[:, 1])),
            }
        )
        print(f"noise {level * 100:.2f}%", flush=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(x, truth_profile / cfg.EI0, "k-", lw=2.0, label="истина")
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(noise_levels)))
    for color, level in zip(colors, noise_levels):
        median_profile = np.median(reconstructed[level], axis=0)
        axes[0].plot(
            x,
            median_profile / cfg.EI0,
            color=color,
            lw=1.4,
            label=f"шум {level * 100:.2f}%",
        )
    axes[0].set_xlabel("$x/L$")
    axes[0].set_ylabel("$EI(x)/EI_0$")
    axes[0].set_title("Медианный восстановленный профиль жёсткости")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].scatter(
        [item["median_x"] for item in report["levels"]],
        [item["median_d"] for item in report["levels"]],
        c=colors,
        s=50,
        zorder=3,
    )
    axes[1].scatter(
        [args.x_crack], [args.d], marker="*", s=180, c="k", label="истина"
    )
    for item in report["levels"]:
        axes[1].annotate(
            f"{item['noise'] * 100:.2f}%",
            (item["median_x"], item["median_d"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    axes[1].set_xlabel("оценка $x_1/L$")
    axes[1].set_ylabel("оценка $d$")
    axes[1].set_title("Медианные оценки параметров")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    args.figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        args.figures / "stiffness_reconstruction_noise.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
