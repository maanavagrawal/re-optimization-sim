"""Generate visual diagnostics for seller archetype behavior."""

from __future__ import annotations

import argparse
from pathlib import Path

from sim.analysis import write_seller_effect_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="outputs/seller_effects",
        help="Directory for generated charts and CSVs.",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=81,
        help="Number of grid points per parameter sweep.",
    )
    args = parser.parse_args()

    outputs = write_seller_effect_outputs(Path(args.output_dir), points=args.points)
    print("Generated seller-effect outputs:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
