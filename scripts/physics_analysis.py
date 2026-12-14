"""Quantify modal blind zones and noise-limited detectability."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from beamcrack.config import BeamConfig
from beamcrack.perturbation import build_perturbation_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/physics_analysis.json"))
    parser.add_argument("--noise-level", type=float, default=0.002)
    parser.add_argument("--grid-points", type=int, default=2001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BeamConfig(n_nodes=401, k_modes=10)
    x_values = np.linspace(cfg.x_min, cfg.x_max, args.grid_points)
    report: dict = {
        "noise_threshold": args.noise_level,
        "x_grid": {
            "x_min": cfg.x_min,
            "x_max": cfg.x_max,
            "points": args.grid_points,
        },
        "supports": {},
    }

    for support in ("simply_supported", "cantilever"):
        model = build_perturbation_model(support, cfg, count=cfg.k_modes)
        shifts_by_d = {}
        free_end_x = np.linspace(0.5, 1.0, 2001) if support == "cantilever" else None
        free_end_shifts_by_d = {}
        for d in (0.1, 0.2, 0.4, 0.6):
            shifts = np.array(
                [model.relative_shifts(float(x), d) for x in x_values]
            )
            shifts_by_d[d] = shifts
            if free_end_x is not None:
                free_end_shifts_by_d[d] = np.array(
                    [model.relative_shifts(float(x), d) for x in free_end_x]
                )

        support_report = {
            "average_useful_modes_by_d": {},
            "blind_fraction_by_mode_count": {},
            "free_end_blind_zone": {},
        }

        for d, shifts in shifts_by_d.items():
            useful = np.abs(shifts) > args.noise_level
            support_report["average_useful_modes_by_d"][str(d)] = {
                "mean_useful_modes": float(useful.sum(axis=1).mean()),
                "median_useful_modes": float(np.median(useful.sum(axis=1))),
                "min_useful_modes": int(useful.sum(axis=1).min()),
                "max_useful_modes": int(useful.sum(axis=1).max()),
            }

            # Blind-sector lengths for the first K modes.
            for k in (1, 2, 3, 4, 5, 6, 8, 10):
                max_shift = np.max(np.abs(shifts[:, :k]), axis=1)
                blind = max_shift <= args.noise_level
                support_report["blind_fraction_by_mode_count"].setdefault(str(k), {})[
                    str(d)
                ] = float(blind.mean())

            if support == "cantilever":
                max_shift = np.max(
                    np.abs(free_end_shifts_by_d[d]), axis=1
                )
                blind = max_shift <= args.noise_level
                # The blind sector of interest is adjacent to the free end.
                end = len(free_end_x)
                start = end
                for index in range(end - 1, -1, -1):
                    if blind[index]:
                        start = index
                    else:
                        break
                support_report["free_end_blind_zone"][str(d)] = {
                    "length_from_free_end": float(1.0 - free_end_x[start])
                    if start < end
                    else 0.0,
                    "start_x": float(free_end_x[start]) if start < end else 1.0,
                }

        # Exact curvature nodes of the simply supported beam.
        if support == "simply_supported":
            support_report["mode_curvature_nodes"] = {
                str(mode): [
                    float(mode_index / mode)
                    for mode_index in range(1, mode)
                    if cfg.x_min <= mode_index / mode <= cfg.x_max
                ]
                for mode in range(1, 7)
            }

        report["supports"][support] = support_report
        print(f"analyzed {support}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
