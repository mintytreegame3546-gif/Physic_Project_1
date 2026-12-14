"""Measure data-generation and single-forward-solve costs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from beamcrack.beam import cracked_modes
from beamcrack.config import BeamConfig
from beamcrack.dataset import make_dataset


def main() -> None:
    cfg = BeamConfig()
    report = {}
    for support in ("simply_supported", "cantilever"):
        start = time.perf_counter()
        make_dataset(support, cfg, size=1000, seed=cfg.seed, noise=True)
        generation_seconds = time.perf_counter() - start

        start = time.perf_counter()
        for _ in range(100):
            cracked_modes(
                support,
                0.33,
                0.3,
                cfg,
                count=cfg.k_modes,
                method="numpy",
            )
        forward_seconds = (time.perf_counter() - start) / 100

        report[support] = {
            "seconds_per_1000_generated_beams": generation_seconds,
            "estimated_seconds_for_15000_beams": generation_seconds * 15.0,
            "seconds_per_forward_solve": forward_seconds,
        }
        print(support, report[support], flush=True)

    output = Path("results/cost_benchmark.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
