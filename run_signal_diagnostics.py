"""Generate diagnostic plots for listing-agent signal quality."""

from __future__ import annotations

import argparse
from pathlib import Path

from sim.analysis import write_signal_diagnostic_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="outputs/signal_diagnostics",
        help="Directory for generated signal diagnostics.",
    )
    parser.add_argument(
        "--skills",
        type=float,
        nargs="+",
        default=[0.55, 0.85],
        help="Signal skill levels to visualize.",
    )
    args = parser.parse_args()

    outputs = write_signal_diagnostic_outputs(
        output_dir=Path(args.output_dir),
        skills=tuple(args.skills),
    )
    print("Generated signal diagnostic outputs:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
