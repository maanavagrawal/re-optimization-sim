"""Generate paired diagnostics for search and offer strategies."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sim.buyers import BuyerPopulationConfig, generate_buyers
from sim.market import MarketConfig, generate_market
from sim.search import ListingView, SearchConfig
from sim.signals import observe_listing_signal
from sim.strategies import DecisionContext, default_strategies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-houses", type=int, default=120)
    parser.add_argument("--output-dir", default="outputs/strategy_diagnostics")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    decision_frame = build_strategy_diagnostic_frame(
        seed=args.seed,
        n_houses=args.n_houses,
    )
    summary_frame = summarize_strategy_diagnostics(decision_frame)

    decisions_csv = output_dir / "strategy_decisions.csv"
    summary_csv = output_dir / "strategy_summary.csv"
    summary_png = output_dir / "strategy_summary.png"

    decision_frame.to_csv(decisions_csv, index=False)
    summary_frame.to_csv(summary_csv, index=False)
    plot_strategy_summary(summary_frame, summary_png)

    print("Generated strategy diagnostic outputs:")
    print(f"- decisions_csv: {decisions_csv}")
    print(f"- summary_csv: {summary_csv}")
    print(f"- summary_png: {summary_png}")
    print()
    print(summary_frame.to_string(index=False))


def build_strategy_diagnostic_frame(seed: int, n_houses: int) -> pd.DataFrame:
    houses = generate_market(MarketConfig(n_houses=n_houses), seed=seed)
    buyer = generate_buyers(BuyerPopulationConfig(n_buyers=1), seed=seed + 1)[0]
    value_rng = np.random.default_rng(seed + 10_000)
    search_config = SearchConfig(winnability_threshold=0.18)

    estimated_values = {
        house.house_id: buyer.estimate_valuation(house, value_rng, houses_seen=index)
        for index, house in enumerate(houses)
    }

    rows = []
    for strategy_index, strategy in enumerate(default_strategies()):
        skill_rng = np.random.default_rng(seed + 20_000 + strategy_index)
        signal_rng = np.random.default_rng(seed + 30_000 + strategy_index)
        decision_rng = np.random.default_rng(seed + 40_000 + strategy_index)
        skill = strategy.sample_skill(skill_rng)

        for houses_seen, house in enumerate(houses):
            listing = ListingView.from_house(house)
            signal = observe_listing_signal(house, skill=skill, rng=signal_rng)
            context = DecisionContext(
                buyer=buyer,
                listing=listing,
                signal=signal,
                estimated_private_value=estimated_values[house.house_id],
                houses_seen=houses_seen,
                search_config=search_config,
            )
            decision = strategy.decide(context, decision_rng)
            offer = decision.offer
            rows.append(
                {
                    "strategy": strategy.name.value,
                    "house_id": house.house_id,
                    "skill": skill,
                    "list_price": listing.list_price,
                    "estimated_private_value": estimated_values[house.house_id],
                    "true_archetype_for_diagnostic": house.seller.archetype.value,
                    "observed_archetype": signal.observed_archetype.value,
                    "estimated_n_competitors": signal.estimated_n_competitors,
                    "estimated_price_floor": signal.estimated_price_floor,
                    "should_offer": decision.should_offer,
                    "offer_price": np.nan if offer is None else offer.price,
                    "bid_to_list": np.nan if offer is None else offer.price / listing.list_price,
                    "close_days": np.nan if offer is None else offer.close_days,
                    "close_probability": np.nan if offer is None else offer.close_probability,
                    "contingency_strength": np.nan if offer is None else offer.contingency_strength,
                    "letter_quality": np.nan if offer is None else offer.letter_quality,
                    "estimated_win_probability": decision.estimated_win_probability,
                    "expected_surplus": decision.expected_surplus,
                    "reason": decision.reason,
                }
            )

    return pd.DataFrame(rows)


def summarize_strategy_diagnostics(decision_frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strategy, frame in decision_frame.groupby("strategy", sort=False):
        offers = frame[frame["should_offer"]]
        rows.append(
            {
                "strategy": strategy,
                "listings_seen": int(len(frame)),
                "offers_made": int(offers.shape[0]),
                "offer_rate": float(offers.shape[0] / len(frame)),
                "mean_bid_to_list": float(offers["bid_to_list"].mean()) if not offers.empty else 0.0,
                "mean_estimated_win_probability": float(
                    offers["estimated_win_probability"].mean()
                )
                if not offers.empty
                else 0.0,
                "mean_expected_surplus": float(offers["expected_surplus"].mean())
                if not offers.empty
                else 0.0,
                "mean_letter_quality": float(offers["letter_quality"].mean())
                if not offers.empty
                else 0.0,
                "mean_close_days": float(offers["close_days"].mean()) if not offers.empty else 0.0,
            }
        )
    return pd.DataFrame(rows)


def plot_strategy_summary(summary_frame: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        ("offer_rate", "Offer rate"),
        ("mean_bid_to_list", "Mean bid/list"),
        ("mean_estimated_win_probability", "Mean estimated win probability"),
        ("mean_expected_surplus", "Mean expected surplus"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    x_labels = summary_frame["strategy"].tolist()

    for axis, (metric, title) in zip(axes.flatten(), metrics, strict=True):
        values = summary_frame[metric].to_numpy(dtype=float)
        axis.bar(x_labels, values, color=["#4C78A8", "#F58518", "#54A24B", "#B279A2"])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
        if metric == "mean_expected_surplus":
            axis.axhline(0, color="black", linewidth=0.8)

    fig.suptitle("Paired Strategy Diagnostics On Shared Buyer/Listings")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
