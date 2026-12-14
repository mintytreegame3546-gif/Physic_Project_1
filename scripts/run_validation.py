"""Run the mandatory numerical validation checks for B1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from beamcrack.analytic import cantilever_frequencies, simply_supported_frequencies
from beamcrack.beam import (
    cracked_modes,
    homogeneous_frequencies,
)
from beamcrack.config import BeamConfig
from beamcrack.perturbation import build_perturbation_model
from beamcrack.visualise import (
    plot_mode_shapes_and_curvature,
    plot_perturbation_validation,
    plot_sensitivity_map,
    plot_spectrum_convergence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-nodes", type=int, default=201)
    parser.add_argument("--mode-count", type=int, default=6)
    parser.add_argument("--beams-per-support", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("results/validation.json"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--skip-beam-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    cfg = BeamConfig(n_nodes=args.n_nodes, k_modes=args.mode_count)
    rng = np.random.default_rng(cfg.seed + 99)

    validation: dict = {
        "algorithm": "Householder tridiagonalisation + implicit QL + inverse iteration",
        "n_nodes": args.n_nodes,
        "mode_count": args.mode_count,
        "supports": {},
    }

    convergence_data = {}
    perturbation_data = {}
    grids = [41, 81, 161, 321]
    d_values = np.array([0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05])

    for support in ("simply_supported", "cantilever"):
        model = build_perturbation_model(support, cfg, count=args.mode_count)
        plot_mode_shapes_and_curvature(
            support,
            model,
            x_crack=0.32,
            path=args.figures / f"modes_{support}.png",
        )
        plot_sensitivity_map(
            model,
            args.figures / f"sensitivity_{support}.png",
            d=0.2,
            mode_count=min(6, args.mode_count),
        )

        # Second-order convergence of the homogeneous spectrum.
        errors = []
        spacing = []
        for n_nodes in grids:
            grid_config = BeamConfig(n_nodes=n_nodes, k_modes=4)
            frequencies = homogeneous_frequencies(
                support,
                grid_config,
                count=4,
                method="own",
                refine=True,
            )
            if support == "simply_supported":
                reference = simply_supported_frequencies(4)
            else:
                reference = cantilever_frequencies(4)
            errors.append(np.abs(frequencies - reference) / reference)
            spacing.append(grid_config.h)
        errors = np.asarray(errors)
        convergence_data[support] = {
            "h": np.asarray(spacing),
            "relative_error": errors,
        }
        observed_orders = np.log2(errors[:-1] / errors[1:])

        # Perturbation check for shallow damage.
        perturbation_values = []
        full_values = []
        x_crack = 0.35
        for d in d_values:
            full = cracked_modes(
                support, x_crack, float(d), cfg, count=4, method="numpy"
            )
            full_values.append(full / model.frequencies[:4] - 1.0)
            perturbation_values.append(
                model.relative_shifts(x_crack, float(d))[:4]
            )
        perturbation_data[support] = {
            "d": d_values,
            "full": np.asarray(full_values),
            "perturbation": np.asarray(perturbation_values),
        }

        support_result = {
            "convergence": {
                "h": spacing,
                "max_relative_error_by_grid": errors.max(axis=1).tolist(),
                "observed_order_first_mode": observed_orders[:, 0].tolist(),
                "observed_order_min_all_modes": observed_orders.min(axis=1).tolist(),
            },
            "perturbation_d_le_0.05": {
                "max_abs_shift_difference": float(
                    np.max(
                        np.abs(
                            perturbation_data[support]["full"]
                            - perturbation_data[support]["perturbation"]
                        )
                    )
                ),
                "max_abs_shift": float(
                    np.max(np.abs(perturbation_data[support]["full"]))
                ),
            },
        }

        if not args.skip_beam_check:
            # Validate the local solver against the library solver on 50
            # independent damaged beams.  The local path uses QR for
            # eigenvalues and LU-based inverse iteration for the first modes.
            differences = []
            for beam in range(args.beams_per_support):
                x_crack = rng.uniform(cfg.x_min, cfg.x_max)
                d = rng.uniform(cfg.d_min, cfg.d_max)
                own = cracked_modes(
                    support,
                    float(x_crack),
                    float(d),
                    cfg,
                    count=cfg.k_modes,
                    method="own",
                    refine=True,
                )
                reference_library = cracked_modes(
                    support,
                    float(x_crack),
                    float(d),
                    cfg,
                    count=cfg.k_modes,
                    method="numpy",
                )
                differences.append(np.abs(own - reference_library) / reference_library)
            differences = np.asarray(differences)
            support_result["local_vs_library_50_beams"] = {
                "max_relative_frequency_difference": float(differences.max()),
                "median_relative_frequency_difference": float(
                    np.median(differences)
                ),
                "max_relative_frequency_difference_mode_1": float(
                    differences[:, 0].max()
                ),
                "beams": args.beams_per_support,
            }
            np.savez_compressed(
                args.figures.parent / "data" / f"validation_errors_{support}.npz",
                differences=differences,
            )

        validation["supports"][support] = support_result
        print(f"validated {support}", flush=True)

    plot_spectrum_convergence(
        convergence_data, args.figures / "spectrum_convergence.png"
    )
    plot_perturbation_validation(
        perturbation_data, args.figures / "perturbation_validation.png"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
