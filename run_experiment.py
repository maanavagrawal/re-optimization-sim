"""Run headline, ablation, and sensitivity experiments."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sim.analysis import (
    calibrated_experiment_config,
    config_with_archetype_prior,
    config_with_auction_tau,
    config_with_market_multiple_offer_rate,
    paired_metric_differences,
    strategy_metric_summary_with_ci,
)
from sim.run import SimulationConfig, run_paired_simulation, summarize_metrics
from sim.sellers import DEFAULT_ARCHETYPE_PRIOR, SellerArchetype
from sim.strategies import FixedSkillFullSystemStrategy, StrategyConfig, ablation_strategies, default_strategies


BASELINE_STRATEGIES = ["naive", "experienced", "bid_optimized"]
FOCAL_STRATEGY = "full_system"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-buyers", type=int, default=160)
    parser.add_argument("--n-houses", type=int, default=360)
    parser.add_argument("--bootstrap-iterations", type=int, default=600)
    parser.add_argument("--sensitivity-buyers", type=int, default=70)
    parser.add_argument("--sensitivity-houses", type=int, default=220)
    parser.add_argument("--output-dir", default="outputs/experiment")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    strategy_config = StrategyConfig(bid_grid_size=25, full_system_grid_size=15)
    base_config = calibrated_experiment_config(
        seed=args.seed,
        n_buyers=args.n_buyers,
        n_houses=args.n_houses,
    )

    headline_metrics, headline_events = run_paired_simulation(
        base_config,
        strategies=default_strategies(strategy_config),
    )
    headline_summary = strategy_metric_summary_with_ci(
        headline_metrics,
        metrics=[
            "cumulative_surplus",
            "did_win",
            "time_to_first_win",
            "offers_made",
            "win_rate_per_offer",
            "mean_overpayment_when_winning",
            "emotional_capital_remaining",
        ],
        iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    headline_pairwise = paired_metric_differences(
        headline_metrics,
        focal_strategy=FOCAL_STRATEGY,
        baseline_strategies=BASELINE_STRATEGIES,
        metric="cumulative_surplus",
        iterations=args.bootstrap_iterations,
        seed=args.seed + 1,
    )

    ablation_metrics, _ablation_events = run_paired_simulation(
        base_config,
        strategies=ablation_strategies(strategy_config),
    )
    ablation_summary = strategy_metric_summary_with_ci(
        ablation_metrics,
        metrics=["cumulative_surplus", "did_win", "time_to_first_win", "offers_made"],
        iterations=args.bootstrap_iterations,
        seed=args.seed + 2,
    )
    ablation_pairwise = paired_metric_differences(
        ablation_metrics,
        focal_strategy=FOCAL_STRATEGY,
        baseline_strategies=[
            "full_no_winnability",
            "full_no_bayes",
            "full_no_bid_opt",
            "full_degraded_signal",
        ],
        metric="cumulative_surplus",
        iterations=args.bootstrap_iterations,
        seed=args.seed + 3,
    )

    sensitivity = run_sensitivity_sweeps(
        base_config=replace(
            base_config,
            seed=args.seed + 100_000,
            n_buyers=args.sensitivity_buyers,
            n_houses=args.sensitivity_houses,
        ),
        strategy_config=strategy_config,
        bootstrap_iterations=max(150, args.bootstrap_iterations // 3),
    )

    headline_metrics.to_csv(output_dir / "headline_buyer_metrics.csv", index=False)
    headline_events.to_csv(output_dir / "headline_auction_events.csv", index=False)
    headline_summary.to_csv(output_dir / "headline_summary.csv", index=False)
    headline_pairwise.to_csv(output_dir / "headline_pairwise.csv", index=False)
    ablation_metrics.to_csv(output_dir / "ablation_buyer_metrics.csv", index=False)
    ablation_summary.to_csv(output_dir / "ablation_summary.csv", index=False)
    ablation_pairwise.to_csv(output_dir / "ablation_pairwise.csv", index=False)
    sensitivity.to_csv(output_dir / "sensitivity.csv", index=False)

    plot_distribution(headline_metrics, output_dir / "distribution_cumulative_surplus.png")
    plot_headline_summary(headline_summary, output_dir / "headline_summary.png")
    plot_ablation_summary(ablation_summary, output_dir / "ablation_summary.png")
    plot_sensitivity(sensitivity, output_dir)
    write_results_md(
        output_dir / "results.md",
        headline_summary=headline_summary,
        headline_pairwise=headline_pairwise,
        ablation_pairwise=ablation_pairwise,
        sensitivity=sensitivity,
        n_buyers=args.n_buyers,
        n_houses=args.n_houses,
        bootstrap_iterations=args.bootstrap_iterations,
    )

    print("Generated experiment outputs in", output_dir)
    print()
    print(_headline_surplus_table(headline_summary).to_string(index=False))
    print()
    print(headline_pairwise.to_string(index=False))


def run_sensitivity_sweeps(
    *,
    base_config: SimulationConfig,
    strategy_config: StrategyConfig,
    bootstrap_iterations: int,
) -> pd.DataFrame:
    rows = []
    sweeps = []

    for value in [0.20, 0.45, 0.70]:
        sweeps.append(
            (
                "multiple_offer_frequency",
                value,
                config_with_market_multiple_offer_rate(base_config, value),
                default_strategies(strategy_config),
            )
        )

    for value in [0.50, 0.55, 0.70, 0.85, 0.95]:
        sweeps.append(
            (
                "signal_quality",
                value,
                replace(base_config, seed=base_config.seed + int(value * 1_000)),
                [
                    *default_strategies(strategy_config)[:3],
                    FixedSkillFullSystemStrategy(value, strategy_config),
                ],
            )
        )

    for value in [0.006, 0.010, 0.020]:
        sweeps.append(
            (
                "seller_selection_tau",
                value,
                config_with_auction_tau(base_config, value),
                default_strategies(strategy_config),
            )
        )

    price_max_prior = {
        SellerArchetype.PRICE_MAX: 0.80,
        SellerArchetype.SPEED: 0.05,
        SellerArchetype.CERTAINTY: 0.07,
        SellerArchetype.EMOTIONAL: 0.05,
        SellerArchetype.DISTRESSED: 0.03,
    }
    for label, prior in [
        (DEFAULT_ARCHETYPE_PRIOR[SellerArchetype.PRICE_MAX], DEFAULT_ARCHETYPE_PRIOR),
        (0.80, price_max_prior),
    ]:
        sweeps.append(
            (
                "price_max_prior_share",
                float(label),
                config_with_archetype_prior(base_config, prior),
                default_strategies(strategy_config),
            )
        )

    for sweep_index, (sweep, value, config, strategies) in enumerate(sweeps):
        metrics, _events = run_paired_simulation(
            replace(config, seed=base_config.seed + 10_000 + sweep_index),
            strategies=strategies,
        )
        summary = summarize_metrics(metrics)
        pairwise = paired_metric_differences(
            metrics,
            focal_strategy=FOCAL_STRATEGY,
            baseline_strategies=BASELINE_STRATEGIES,
            metric="cumulative_surplus",
            iterations=bootstrap_iterations,
            seed=base_config.seed + 20_000 + sweep_index,
        )
        best_baseline = summary[summary["strategy"].isin(BASELINE_STRATEGIES)][
            "mean_cumulative_surplus"
        ].max()
        full_mean = float(
            summary.loc[summary["strategy"] == FOCAL_STRATEGY, "mean_cumulative_surplus"].iloc[0]
        )
        rows.append(
            {
                "sweep": sweep,
                "value": value,
                "full_system_mean_surplus": full_mean,
                "best_baseline_mean_surplus": float(best_baseline),
                "full_vs_best_baseline_delta": float(full_mean - best_baseline),
                "full_vs_best_baseline_pct": float((full_mean - best_baseline) / abs(best_baseline))
                if best_baseline != 0
                else np.nan,
                "full_win_rate": float(
                    summary.loc[summary["strategy"] == FOCAL_STRATEGY, "win_rate"].iloc[0]
                ),
                "full_mean_time_to_win": float(
                    summary.loc[
                        summary["strategy"] == FOCAL_STRATEGY,
                        "mean_time_to_first_win",
                    ].iloc[0]
                ),
                "min_pairwise_delta_ci_low": float(pairwise["ci_low"].min())
                if not pairwise.empty
                else np.nan,
            }
        )

    return pd.DataFrame(rows)


def plot_headline_summary(summary: pd.DataFrame, output_path: Path) -> None:
    surplus = _headline_surplus_table(summary)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(surplus["strategy"], surplus["mean"], color=["#4C78A8", "#F58518", "#54A24B", "#B279A2"])
    ax.errorbar(
        surplus["strategy"],
        surplus["mean"],
        yerr=[
            surplus["mean"] - surplus["ci_low"],
            surplus["ci_high"] - surplus["mean"],
        ],
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    ax.set_title("Mean Cumulative Buyer Surplus With 95% Bootstrap CIs")
    ax.set_ylabel("Surplus")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_ablation_summary(summary: pd.DataFrame, output_path: Path) -> None:
    surplus = summary[summary["metric"] == "cumulative_surplus"].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(surplus["strategy"], surplus["mean"], color="#5DA5DA")
    ax.errorbar(
        surplus["strategy"],
        surplus["mean"],
        yerr=[surplus["mean"] - surplus["ci_low"], surplus["ci_high"] - surplus["mean"]],
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    ax.set_title("FULL_SYSTEM Ablations: Mean Cumulative Surplus")
    ax.set_ylabel("Surplus")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_distribution(metrics: pd.DataFrame, output_path: Path) -> None:
    strategies = metrics["strategy"].drop_duplicates().tolist()
    values = [
        metrics.loc[metrics["strategy"] == strategy, "cumulative_surplus"].to_numpy()
        for strategy in strategies
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(values, tick_labels=strategies, showfliers=True)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Per-Buyer Cumulative Surplus Distribution")
    ax.set_ylabel("Cumulative surplus")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_sensitivity(sensitivity: pd.DataFrame, output_dir: Path) -> None:
    for sweep, frame in sensitivity.groupby("sweep", sort=False):
        frame = frame.sort_values("value")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(frame["value"], frame["full_vs_best_baseline_pct"] * 100.0, marker="o")
        ax.axhline(15.0, color="#54A24B", linestyle="--", linewidth=1, label="15% target")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"Sensitivity: {sweep}")
        ax.set_xlabel(sweep)
        ax.set_ylabel("FULL_SYSTEM vs best baseline surplus (%)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output_dir / f"sensitivity_{sweep}.png", dpi=180)
        plt.close(fig)


def write_results_md(
    output_path: Path,
    *,
    headline_summary: pd.DataFrame,
    headline_pairwise: pd.DataFrame,
    ablation_pairwise: pd.DataFrame,
    sensitivity: pd.DataFrame,
    n_buyers: int,
    n_houses: int,
    bootstrap_iterations: int,
) -> None:
    surplus = _headline_surplus_table(headline_summary)
    full_row = surplus[surplus["strategy"] == FOCAL_STRATEGY].iloc[0]
    best_baseline_row = surplus[surplus["strategy"].isin(BASELINE_STRATEGIES)].sort_values(
        "mean",
        ascending=False,
    ).iloc[0]
    best_pairwise = headline_pairwise[
        headline_pairwise["baseline_strategy"] == best_baseline_row["strategy"]
    ].iloc[0]
    improvement = float(best_pairwise["percent_improvement"])
    ci_condition = (
        full_row["ci_low"] > best_baseline_row["ci_high"]
        if improvement > 0
        else False
    )
    material = improvement >= 0.15 and ci_condition

    degraded = ablation_pairwise[
        ablation_pairwise["baseline_strategy"] == "full_degraded_signal"
    ]
    degraded_text = "not available"
    if not degraded.empty:
        row = degraded.iloc[0]
        degraded_text = (
            f"FULL_SYSTEM minus degraded signal: {row['mean_difference']:.0f} "
            f"({row['percent_improvement']:.1%})."
        )
    no_bid_opt = ablation_pairwise[ablation_pairwise["baseline_strategy"] == "full_no_bid_opt"]
    no_bid_opt_text = "No bid-optimization ablation not available."
    if not no_bid_opt.empty:
        row = no_bid_opt.iloc[0]
        no_bid_opt_text = (
            f"FULL_SYSTEM minus no-bid-optimization ablation: "
            f"{row['mean_difference']:.0f} ({row['percent_improvement']:.1%})."
        )

    text = f"""# Results

This is a simulation diagnostic run, not yet a final production-scale estimate.

Configuration:
- Buyers: {n_buyers}
- Houses: {n_houses}
- Bootstrap iterations: {bootstrap_iterations}

## Headline

Best baseline by mean cumulative surplus: `{best_baseline_row['strategy']}` at {best_baseline_row['mean']:.0f}.
`FULL_SYSTEM` mean cumulative surplus: {full_row['mean']:.0f}.
Paired improvement over best baseline: {improvement:.1%}.

Material-support criterion met in this run: **{material}**.

The strict hypothesis requires at least 15% mean improvement and non-overlapping 95% CIs. This run should be treated as falsifying or unsupported if the criterion above is false.

## Ablations

{degraded_text}

{no_bid_opt_text}

Ablations are a separate paired comparison on the same market/buyer seed where possible. Use `ablation_pairwise.csv` to inspect which components are carrying the effect. If `full_no_winnability`, `full_no_bayes`, or `full_no_bid_opt` is indistinguishable from full system, that component is not earning its place under this calibration.

## Sensitivity

Sensitivity results are in `sensitivity.csv` and `sensitivity_*.png`. These runs use smaller sample sizes by default, so they are directional checks, not final proof.

## Files

- `headline_summary.csv`
- `headline_pairwise.csv`
- `ablation_summary.csv`
- `ablation_pairwise.csv`
- `sensitivity.csv`
- `distribution_cumulative_surplus.png`
"""
    output_path.write_text(text)


def _headline_surplus_table(summary: pd.DataFrame) -> pd.DataFrame:
    return summary[summary["metric"] == "cumulative_surplus"].copy()


if __name__ == "__main__":
    main()
