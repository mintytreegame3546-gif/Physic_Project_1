"""Generate the synthetic data sets used by the B1 project."""

from __future__ import annotations

import argparse
from pathlib import Path

from beamcrack.config import BeamConfig, SUPPORTED_BEAMS
from beamcrack.dataset import make_dataset, save_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--support",
        choices=SUPPORTED_BEAMS,
        action="append",
        help="beam type to generate (default: both)",
    )
    parser.add_argument("--size", type=int, default=None, help="number of beams")
    parser.add_argument("--n-nodes", type=int, default=201)
    parser.add_argument("--k-modes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--output-dir", type=Path, default=Path("results/data"))
    parser.add_argument("--suffix", default="")
    parser.add_argument("--no-noise", action="store_true")
    parser.add_argument("--progress-every", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    supports = args.support or list(SUPPORTED_BEAMS)
    cfg = BeamConfig(
        n_nodes=args.n_nodes,
        k_modes=args.k_modes,
        seed=args.seed,
    )
    for index, support in enumerate(supports):
        dataset = make_dataset(
            support,
            cfg,
            size=args.size,
            seed=args.seed + index,
            noise=not args.no_noise,
            progress_every=args.progress_every,
        )
        suffix = args.suffix
        path = args.output_dir / f"b1_{support}{suffix}.npz"
        save_dataset(dataset, path)
        print(f"saved {path} ({len(dataset['x'])} samples)", flush=True)


if __name__ == "__main__":
    main()
