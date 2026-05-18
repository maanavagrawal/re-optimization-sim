"""Run diagnosis-only FULL_SYSTEM failure diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

from sim.diagnostics import DiagnosticsRunConfig, run_diagnostics, schema_frame, schema_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print the offer-log schema and exit without running diagnostics.",
    )
    parser.add_argument(
        "--write-schema",
        type=Path,
        help="Optional path to write the schema as CSV without running diagnostics.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-buyers", type=int, default=80)
    parser.add_argument("--n-houses", type=int, default=220)
    parser.add_argument("--bootstrap-iterations", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/diagnostics"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.write_schema is not None:
        args.write_schema.parent.mkdir(parents=True, exist_ok=True)
        schema_frame().to_csv(args.write_schema, index=False)

    if args.schema or args.write_schema is not None:
        print(schema_markdown())
        print()
        print("No diagnostic data generated.")
        return

    artifacts = run_diagnostics(
        DiagnosticsRunConfig(
            seed=args.seed,
            n_buyers=args.n_buyers,
            n_houses=args.n_houses,
            bootstrap_iterations=args.bootstrap_iterations,
            output_dir=args.output_dir,
        )
    )
    print(f"Generated diagnostics in {artifacts.output_dir}")
    print(f"- diagnostics_results.md: {artifacts.diagnostics_results_md}")
    print(f"- diagnosis.md: {artifacts.diagnosis_md}")
    print(f"- decomposition_table.csv: {artifacts.decomposition_csv}")
    for name, path in artifacts.plots.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
