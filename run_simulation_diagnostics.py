"""Run a small paired strategy simulation and write outcome diagnostics."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sim.run import SimulationConfig, run_paired_simulation, summarize_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-buyers", type=int, default=50)
    parser.add_argument("--n-houses", type=int, default=180)
    parser.add_argument("--output-dir", default="outputs/simulation_diagnostics")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_frame, events_frame = run_paired_simulation(
        SimulationConfig(
            seed=args.seed,
            n_buyers=args.n_buyers,
            n_houses=args.n_houses,
        )
    )
    summary_frame = summarize_metrics(metrics_frame)

    metrics_csv = output_dir / "buyer_metrics.csv"
    events_csv = output_dir / "auction_events.csv"
    summary_csv = output_dir / "summary.csv"
    summary_png = output_dir / "summary.png"

    metrics_frame.to_csv(metrics_csv, index=False)
    events_frame.to_csv(events_csv, index=False)
    summary_frame.to_csv(summary_csv, index=False)
    plot_simulation_summary(summary_frame, summary_png)

    print("Generated simulation diagnostic outputs:")
    print(f"- metrics_csv: {metrics_csv}")
    print(f"- events_csv: {events_csv}")
    print(f"- summary_csv: {summary_csv}")
    print(f"- summary_png: {summary_png}")
    print()
    print(summary_frame.to_string(index=False))


def plot_simulation_summary(summary_frame: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        ("mean_cumulative_surplus", "Mean cumulative surplus"),
        ("win_rate", "Buyer win rate"),
        ("mean_time_to_first_win", "Mean time to first win"),
        ("mean_offers_made", "Mean offers made"),
    ]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    x_labels = summary_frame["strategy"].tolist()

    for axis, (metric, title) in zip(axes.flatten(), metrics, strict=True):
        axis.bar(x_labels, summary_frame[metric].to_numpy(dtype=float), color=colors)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
        if metric == "mean_cumulative_surplus":
            axis.axhline(0, color="black", linewidth=0.8)

    fig.suptitle("Auction-Measured Paired Simulation Diagnostics")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
