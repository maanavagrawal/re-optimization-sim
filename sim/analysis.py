"""Analysis and plotting helpers for simulation outputs."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sim.auction import DEFAULT_SELECTION_TAU, FirstPriceSealedBidAuction
from sim.buyers import BuyerPopulationConfig
from sim.market import MarketConfig
from sim.run import SimulationConfig
from sim.search import SearchConfig
from sim.signals import confusion_matrix_frame
from sim.sellers import Offer, Seller, SellerArchetype


ARCHETYPE_ORDER = [
    SellerArchetype.PRICE_MAX.value,
    SellerArchetype.SPEED.value,
    SellerArchetype.CERTAINTY.value,
    SellerArchetype.EMOTIONAL.value,
    SellerArchetype.DISTRESSED.value,
]

HANDCRAFTED_OFFER_ORDER = [
    "safe",
    "fast",
    "high_price",
    "personal",
    "low_cash_fast",
]

DEFAULT_METRICS = [
    "cumulative_surplus",
    "did_win",
    "time_to_first_win",
    "offers_made",
    "win_rate_per_offer",
    "mean_overpayment_when_winning",
    "emotional_capital_remaining",
]


def calibrated_experiment_config(
    *,
    seed: int = 2026,
    n_buyers: int = 200,
    n_houses: int = 450,
) -> SimulationConfig:
    """Return a harder default config for experiment diagnostics."""

    return SimulationConfig(
        seed=seed,
        n_buyers=n_buyers,
        n_houses=n_houses,
        market_config=MarketConfig(
            n_houses=n_houses,
            median_home_value=820_000,
            home_value_sigma=0.26,
            median_sale_to_list_ratio=1.04,
            p_multiple_offers=0.60,
            mean_competitors_given_multiple=5.4,
        ),
        buyer_config=BuyerPopulationConfig(
            n_buyers=n_buyers,
            median_budget=765_000,
            budget_sigma=0.28,
            preference_intensity=0.13,
        ),
        search_config=SearchConfig(
            recent_sale_to_list_ratio=1.04,
            competitor_bid_sigma=0.052,
            winnability_threshold=0.24,
        ),
        competitor_sale_to_list_mean=1.045,
        competitor_sale_to_list_sigma=0.052,
        loss_emotional_cost=1.0,
    )


def bootstrap_mean_ci(
    values: np.ndarray | pd.Series | list[float],
    *,
    confidence: float = 0.95,
    iterations: int = 1_000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Return mean and percentile bootstrap CI for an array of buyer-level values."""

    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("values cannot be empty")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if iterations <= 0:
        raise ValueError("iterations must be positive")

    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=float)
    for index in range(iterations):
        sample = rng.choice(array, size=array.size, replace=True)
        means[index] = sample.mean()

    alpha = 1.0 - confidence
    return (
        float(array.mean()),
        float(np.quantile(means, alpha / 2.0)),
        float(np.quantile(means, 1.0 - alpha / 2.0)),
    )


def strategy_metric_summary_with_ci(
    metrics_frame: pd.DataFrame,
    metrics: list[str] | None = None,
    *,
    iterations: int = 1_000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Summarize strategy metrics with buyer-level bootstrap CIs."""

    metrics = metrics or DEFAULT_METRICS
    rows = []
    for strategy, frame in metrics_frame.groupby("strategy", sort=False):
        for metric in metrics:
            mean, ci_low, ci_high = bootstrap_mean_ci(
                frame[metric].astype(float),
                iterations=iterations,
                seed=seed + _stable_seed_offset(strategy, metric),
            )
            rows.append(
                {
                    "strategy": strategy,
                    "metric": metric,
                    "mean": mean,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "n": int(frame.shape[0]),
                }
            )
    return pd.DataFrame(rows)


def paired_metric_differences(
    metrics_frame: pd.DataFrame,
    *,
    focal_strategy: str = "full_system",
    baseline_strategies: list[str] | None = None,
    metric: str = "cumulative_surplus",
    iterations: int = 1_000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Compute paired buyer-level differences between focal and baselines."""

    baseline_strategies = baseline_strategies or ["naive", "experienced", "bid_optimized"]
    pivot = metrics_frame.pivot(index="buyer_id", columns="strategy", values=metric)
    if focal_strategy not in pivot.columns:
        raise ValueError(f"missing focal strategy: {focal_strategy}")

    rows = []
    for baseline in baseline_strategies:
        if baseline not in pivot.columns:
            continue
        paired = pivot[[focal_strategy, baseline]].dropna()
        deltas = paired[focal_strategy] - paired[baseline]
        mean, ci_low, ci_high = bootstrap_mean_ci(
            deltas,
            iterations=iterations,
            seed=seed + _stable_seed_offset(focal_strategy, baseline, metric),
        )
        baseline_mean = float(paired[baseline].mean())
        percent_improvement = mean / abs(baseline_mean) if baseline_mean != 0 else np.nan
        rows.append(
            {
                "focal_strategy": focal_strategy,
                "baseline_strategy": baseline,
                "metric": metric,
                "baseline_mean": baseline_mean,
                "focal_mean": float(paired[focal_strategy].mean()),
                "mean_difference": mean,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "percent_improvement": percent_improvement,
                "n": int(paired.shape[0]),
            }
        )
    return pd.DataFrame(rows)


def non_overlapping_ci(
    first_low: float,
    first_high: float,
    second_low: float,
    second_high: float,
) -> bool:
    return first_low > second_high or second_low > first_high


def config_with_market_multiple_offer_rate(
    config: SimulationConfig,
    p_multiple_offers: float,
) -> SimulationConfig:
    market = config.resolved_market_config()
    return replace(
        config,
        market_config=replace(market, p_multiple_offers=p_multiple_offers),
    )


def config_with_auction_tau(config: SimulationConfig, tau: float) -> SimulationConfig:
    return replace(config, auction_tau=tau)


def config_with_archetype_prior(
    config: SimulationConfig,
    archetype_prior: dict[SellerArchetype, float],
) -> SimulationConfig:
    market = config.resolved_market_config()
    return replace(config, market_config=replace(market, archetype_prior=archetype_prior))


def _stable_seed_offset(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    return sum((index + 1) * ord(char) for index, char in enumerate(text)) % 100_000


def handcrafted_offers() -> list[Offer]:
    """Return fixed offers that expose archetype differences."""

    return [
        Offer(
            buyer_id="safe",
            price=1_005_000,
            close_days=30,
            close_probability=0.99,
            contingency_strength=1.0,
            letter_quality=0.2,
        ),
        Offer(
            buyer_id="fast",
            price=995_000,
            close_days=14,
            close_probability=0.96,
            contingency_strength=0.8,
            letter_quality=0.4,
        ),
        Offer(
            buyer_id="high_price",
            price=1_045_000,
            close_days=45,
            close_probability=0.78,
            contingency_strength=0.25,
            letter_quality=0.1,
        ),
        Offer(
            buyer_id="personal",
            price=1_000_000,
            close_days=30,
            close_probability=0.92,
            contingency_strength=0.5,
            letter_quality=1.0,
            latent_emotional_fit=0.7,
        ),
        Offer(
            buyer_id="low_cash_fast",
            price=930_000,
            close_days=12,
            close_probability=0.99,
            contingency_strength=1.0,
            letter_quality=0.0,
        ),
    ]


def baseline_archetype_sellers() -> list[Seller]:
    """Return fixed sellers for side-by-side archetype comparison."""

    common = {
        "list_price": 1_000_000,
        "market_value": 1_030_000,
        "price_floor": 950_000,
    }
    return [
        Seller(SellerArchetype.PRICE_MAX, **common, target_close_days=30),
        Seller(SellerArchetype.SPEED, **common, target_close_days=14, urgency=0.09),
        Seller(
            SellerArchetype.CERTAINTY,
            **common,
            target_close_days=30,
            certainty_beta=2.5,
        ),
        Seller(
            SellerArchetype.EMOTIONAL,
            **common,
            target_close_days=30,
            emotional_weight=0.07,
            idiosyncratic_weight=0.04,
        ),
        Seller(SellerArchetype.DISTRESSED, **common, target_close_days=12, urgency=0.09),
    ]


def seller_choice_probability_frame(
    sellers: Iterable[Seller] | None = None,
    offers: Iterable[Offer] | None = None,
    tau: float = DEFAULT_SELECTION_TAU,
) -> pd.DataFrame:
    """Build a tidy table of utilities and softmax probabilities."""

    sellers = list(sellers or baseline_archetype_sellers())
    offers = list(offers or handcrafted_offers())
    auction = FirstPriceSealedBidAuction(tau=tau)
    rows = []

    for seller in sellers:
        evaluated = auction.evaluate(seller, offers)
        for offer, utility, probability in zip(
            evaluated.offers,
            evaluated.utilities,
            evaluated.probabilities,
            strict=True,
        ):
            rows.append(
                {
                    "archetype": seller.archetype.value,
                    "offer": offer.buyer_id,
                    "utility": utility,
                    "probability": probability,
                }
            )

    return pd.DataFrame(rows)


def seller_parameter_sweep_frame(
    points: int = 81,
    tau: float = DEFAULT_SELECTION_TAU,
) -> pd.DataFrame:
    """Build probability curves for the seller-behavior knobs."""

    if points < 2:
        raise ValueError("points must be at least 2")

    rows: list[dict[str, float | str]] = []
    rows.extend(
        _sweep_price_max_risk_penalty(points=points, tau=tau),
    )
    rows.extend(
        _sweep_speed_urgency(points=points, tau=tau),
    )
    rows.extend(
        _sweep_certainty_beta(points=points, tau=tau),
    )
    rows.extend(
        _sweep_emotional_weight(points=points, tau=tau),
    )
    rows.extend(
        _sweep_distressed_floor(points=points, tau=tau),
    )
    return pd.DataFrame(rows)


def write_seller_effect_outputs(
    output_dir: str | Path = "outputs/seller_effects",
    points: int = 81,
    tau: float = DEFAULT_SELECTION_TAU,
) -> dict[str, Path]:
    """Write seller-effect CSVs and PNG charts."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    choice_frame = seller_choice_probability_frame(tau=tau)
    sweep_frame = seller_parameter_sweep_frame(points=points, tau=tau)

    choice_csv = output_path / "archetype_offer_probabilities.csv"
    sweep_csv = output_path / "parameter_sweeps.csv"
    choice_png = output_path / "archetype_offer_probabilities.png"
    sweep_png = output_path / "parameter_sweeps.png"

    choice_frame.to_csv(choice_csv, index=False)
    sweep_frame.to_csv(sweep_csv, index=False)
    plot_archetype_offer_probabilities(choice_frame, choice_png)
    plot_parameter_sweeps(sweep_frame, sweep_png)

    return {
        "choice_csv": choice_csv,
        "sweep_csv": sweep_csv,
        "choice_png": choice_png,
        "sweep_png": sweep_png,
    }


def write_signal_diagnostic_outputs(
    output_dir: str | Path = "outputs/signal_diagnostics",
    skills: tuple[float, ...] = (0.55, 0.85),
) -> dict[str, Path]:
    """Write confusion-matrix diagnostics for selected signal skills."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    frame = pd.concat([confusion_matrix_frame(skill) for skill in skills], ignore_index=True)
    confusion_csv = output_path / "archetype_confusion_matrices.csv"
    confusion_png = output_path / "archetype_confusion_matrices.png"

    frame.to_csv(confusion_csv, index=False)
    plot_signal_confusion_matrices(frame, confusion_png)
    return {"confusion_csv": confusion_csv, "confusion_png": confusion_png}


def plot_archetype_offer_probabilities(frame: pd.DataFrame, output_path: str | Path) -> None:
    """Plot a heatmap of offer choice probabilities by seller archetype."""

    heatmap = (
        frame.pivot(index="archetype", columns="offer", values="probability")
        .reindex(index=ARCHETYPE_ORDER, columns=HANDCRAFTED_OFFER_ORDER)
        .fillna(0.0)
    )

    fig, ax = plt.subplots(figsize=(10, 5.8))
    image = ax.imshow(heatmap.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")

    ax.set_title("Seller Choice Probability For The Same Five Offers")
    ax.set_xlabel("Offer")
    ax.set_ylabel("Seller archetype")
    ax.set_xticks(np.arange(len(heatmap.columns)))
    ax.set_xticklabels(heatmap.columns, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(heatmap.index)))
    ax.set_yticklabels(heatmap.index)

    for y_index, archetype in enumerate(heatmap.index):
        for x_index, offer in enumerate(heatmap.columns):
            value = heatmap.loc[archetype, offer]
            text_color = "white" if value < 0.45 else "black"
            ax.text(x_index, y_index, f"{value:.2f}", ha="center", va="center", color=text_color)

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Probability selected")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_parameter_sweeps(frame: pd.DataFrame, output_path: str | Path) -> None:
    """Plot how selected seller-choice probabilities move as parameters vary."""

    sweep_order = [
        "price_max_risk_penalty",
        "speed_urgency",
        "certainty_beta",
        "emotional_weight",
        "distressed_price_floor",
    ]
    offer_focus = {
        "price_max_risk_penalty": ["safe_lower", "risky_higher"],
        "speed_urgency": ["fast", "high_price"],
        "certainty_beta": ["safe", "high_price"],
        "emotional_weight": ["personal", "high_price"],
        "distressed_price_floor": ["low_cash_fast", "fast", "safe"],
    }
    titles = {
        "price_max_risk_penalty": "Price-max: risk penalty",
        "speed_urgency": "Speed: urgency",
        "certainty_beta": "Certainty: close-probability beta",
        "emotional_weight": "Emotional: letter weight",
        "distressed_price_floor": "Distressed: hard price floor",
    }

    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    axes_flat = axes.flatten()

    for axis, sweep_name in zip(axes_flat, sweep_order, strict=False):
        sweep = frame[frame["sweep"] == sweep_name]
        parameter_name = str(sweep["parameter"].iloc[0])
        for offer in offer_focus[sweep_name]:
            offer_frame = sweep[sweep["offer"] == offer].sort_values("parameter_value")
            x_values = offer_frame["parameter_value"]
            x_label = parameter_name
            if parameter_name == "price_floor":
                x_values = x_values / 1_000_000
                x_label = "price_floor ($M)"
            axis.plot(
                x_values,
                offer_frame["probability"],
                label=offer,
                linewidth=2,
            )

        axis.set_title(titles[sweep_name])
        axis.set_xlabel(x_label)
        axis.set_ylabel("Probability selected")
        axis.set_ylim(-0.03, 1.03)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)

    axes_flat[-1].axis("off")
    fig.suptitle("How Seller Parameters Change Auction Outcomes", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_signal_confusion_matrices(frame: pd.DataFrame, output_path: str | Path) -> None:
    """Plot archetype signal confusion matrices for one or more skills."""

    skills = sorted(frame["skill"].unique())
    fig, axes = plt.subplots(
        1,
        len(skills),
        figsize=(6.4 * len(skills), 5.4),
        squeeze=False,
        constrained_layout=True,
    )

    for axis_index, (axis, skill) in enumerate(zip(axes.flatten(), skills, strict=True)):
        skill_frame = frame[frame["skill"] == skill]
        heatmap = (
            skill_frame.pivot(
                index="true_archetype",
                columns="observed_archetype",
                values="probability",
            )
            .reindex(index=ARCHETYPE_ORDER, columns=ARCHETYPE_ORDER)
            .fillna(0.0)
        )
        image = axis.imshow(heatmap.to_numpy(), cmap="magma", vmin=0, vmax=1, aspect="auto")
        axis.set_title(f"skill = {skill:.2f}")
        axis.set_xlabel("Observed signal")
        axis.set_ylabel("True archetype" if axis_index == 0 else "")
        axis.set_xticks(np.arange(len(heatmap.columns)))
        axis.set_xticklabels(heatmap.columns, rotation=25, ha="right")
        axis.set_yticks(np.arange(len(heatmap.index)))
        axis.set_yticklabels(heatmap.index if axis_index == 0 else [])

        for y_index, true_archetype in enumerate(heatmap.index):
            for x_index, observed_archetype in enumerate(heatmap.columns):
                value = heatmap.loc[true_archetype, observed_archetype]
                text_color = "white" if value < 0.45 else "black"
                axis.text(
                    x_index,
                    y_index,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                )

    colorbar = fig.colorbar(image, ax=axes.ravel().tolist())
    colorbar.set_label("P(observed | true)")
    fig.suptitle("Listing-Agent Archetype Signal Confusion")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _sweep_price_max_risk_penalty(points: int, tau: float) -> list[dict[str, float | str]]:
    offers = [
        Offer(
            "safe_lower",
            price=1_020_000,
            close_probability=0.99,
            contingency_strength=1.0,
        ),
        Offer(
            "risky_higher",
            price=1_040_000,
            close_probability=0.25,
            contingency_strength=0.5,
        ),
    ]
    values = np.linspace(0.0, 0.10, points)
    return _sweep_rows(
        sweep="price_max_risk_penalty",
        parameter="risk_penalty",
        values=values,
        offers=offers,
        seller_factory=lambda value: Seller(
            SellerArchetype.PRICE_MAX,
            list_price=1_000_000,
            market_value=1_030_000,
            price_floor=920_000,
            risk_penalty=float(value),
            contingency_penalty=0.012,
        ),
        tau=tau,
    )


def _sweep_speed_urgency(points: int, tau: float) -> list[dict[str, float | str]]:
    offers = [
        Offer("fast", price=995_000, close_days=14, close_probability=0.96),
        Offer("high_price", price=1_045_000, close_days=45, close_probability=0.80),
    ]
    values = np.linspace(0.0, 0.12, points)
    return _sweep_rows(
        sweep="speed_urgency",
        parameter="urgency",
        values=values,
        offers=offers,
        seller_factory=lambda value: Seller(
            SellerArchetype.SPEED,
            list_price=1_000_000,
            market_value=1_030_000,
            price_floor=920_000,
            target_close_days=14,
            urgency=float(value),
        ),
        tau=tau,
    )


def _sweep_certainty_beta(points: int, tau: float) -> list[dict[str, float | str]]:
    offers = [
        Offer(
            "safe",
            price=1_000_000,
            close_probability=0.99,
            contingency_strength=1.0,
        ),
        Offer(
            "high_price",
            price=1_120_000,
            close_probability=0.94,
            contingency_strength=0.25,
        ),
    ]
    values = np.linspace(1.01, 4.0, points)
    return _sweep_rows(
        sweep="certainty_beta",
        parameter="certainty_beta",
        values=values,
        offers=offers,
        seller_factory=lambda value: Seller(
            SellerArchetype.CERTAINTY,
            list_price=1_000_000,
            market_value=1_030_000,
            price_floor=920_000,
            certainty_beta=float(value),
        ),
        tau=tau,
    )


def _sweep_emotional_weight(points: int, tau: float) -> list[dict[str, float | str]]:
    offers = [
        Offer("personal", price=1_000_000, letter_quality=1.0, latent_emotional_fit=0.35),
        Offer("high_price", price=1_045_000, letter_quality=0.0, latent_emotional_fit=0.0),
    ]
    values = np.linspace(0.0, 0.10, points)
    return _sweep_rows(
        sweep="emotional_weight",
        parameter="emotional_weight",
        values=values,
        offers=offers,
        seller_factory=lambda value: Seller(
            SellerArchetype.EMOTIONAL,
            list_price=1_000_000,
            market_value=1_030_000,
            price_floor=920_000,
            emotional_weight=float(value),
            idiosyncratic_weight=0.035,
        ),
        tau=tau,
    )


def _sweep_distressed_floor(points: int, tau: float) -> list[dict[str, float | str]]:
    offers = [
        Offer("low_cash_fast", price=930_000, close_days=12, close_probability=0.99),
        Offer("fast", price=995_000, close_days=12, close_probability=0.97),
        Offer("safe", price=1_015_000, close_days=30, close_probability=0.95),
    ]
    values = np.linspace(900_000, 1_020_000, points)
    return _sweep_rows(
        sweep="distressed_price_floor",
        parameter="price_floor",
        values=values,
        offers=offers,
        seller_factory=lambda value: Seller(
            SellerArchetype.DISTRESSED,
            list_price=1_000_000,
            market_value=1_030_000,
            price_floor=float(value),
            target_close_days=12,
            urgency=0.09,
        ),
        tau=tau,
    )


def _sweep_rows(
    *,
    sweep: str,
    parameter: str,
    values: np.ndarray,
    offers: list[Offer],
    seller_factory,
    tau: float,
) -> list[dict[str, float | str]]:
    rows = []
    auction = FirstPriceSealedBidAuction(tau=tau)

    for value in values:
        seller = seller_factory(value)
        evaluated = auction.evaluate(seller, offers)
        for offer, utility, probability in zip(
            evaluated.offers,
            evaluated.utilities,
            evaluated.probabilities,
            strict=True,
        ):
            rows.append(
                {
                    "sweep": sweep,
                    "parameter": parameter,
                    "parameter_value": float(value),
                    "archetype": seller.archetype.value,
                    "offer": offer.buyer_id,
                    "utility": utility,
                    "probability": probability,
                }
            )

    return rows
