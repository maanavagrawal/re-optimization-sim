"""Simulation orchestration and outcome aggregation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from sim.auction import FirstPriceSealedBidAuction
from sim.buyers import Buyer, BuyerPopulationConfig, generate_buyers
from sim.market import House, MarketConfig, generate_market
from sim.search import ListingView, SearchConfig
from sim.sellers import Offer, SellerArchetype
from sim.signals import SignalModelConfig, observe_listing_signal
from sim.strategies import (
    BuyerAgentStrategy,
    DecisionContext,
    StrategyName,
    default_strategies,
)


BUYER_OFFER_PREFIX = "buyer:"
COMPETITOR_OFFER_PREFIX = "competitor:"


@dataclass(frozen=True)
class SimulationConfig:
    """Config for paired 90-day strategy simulations."""

    n_houses: int = 500
    n_buyers: int = 200
    days: int = 90
    seed: int = 2026
    stop_on_first_win: bool = True
    loss_emotional_cost: float = 1.0
    search_config: SearchConfig = SearchConfig()
    market_config: MarketConfig | None = None
    buyer_config: BuyerPopulationConfig | None = None
    signal_config: SignalModelConfig | None = None
    auction_tau: float = 0.010
    competitor_sale_to_list_mean: float = 1.03
    competitor_sale_to_list_sigma: float = 0.045

    def __post_init__(self) -> None:
        if self.n_houses <= 0:
            raise ValueError("n_houses must be positive")
        if self.n_buyers <= 0:
            raise ValueError("n_buyers must be positive")
        if self.days <= 0:
            raise ValueError("days must be positive")
        if self.loss_emotional_cost < 0:
            raise ValueError("loss_emotional_cost cannot be negative")
        if self.auction_tau <= 0:
            raise ValueError("auction_tau must be positive")
        if self.competitor_sale_to_list_mean <= 0:
            raise ValueError("competitor_sale_to_list_mean must be positive")
        if self.competitor_sale_to_list_sigma <= 0:
            raise ValueError("competitor_sale_to_list_sigma must be positive")

    def resolved_market_config(self) -> MarketConfig:
        config = self.market_config or MarketConfig()
        return replace(config, n_houses=self.n_houses, days=self.days)

    def resolved_buyer_config(self) -> BuyerPopulationConfig:
        config = self.buyer_config or BuyerPopulationConfig()
        return replace(config, n_buyers=self.n_buyers)


@dataclass(frozen=True)
class BuyerRunMetrics:
    """Outcome metrics for one buyer under one strategy."""

    buyer_id: int
    strategy: StrategyName
    cumulative_surplus: float
    did_win: bool
    time_to_first_win: float
    offers_made: int
    wins: int
    win_rate_per_offer: float
    mean_overpayment_when_winning: float
    emotional_capital_remaining: float


def run_paired_simulation(
    config: SimulationConfig | None = None,
    strategies: Iterable[BuyerAgentStrategy] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all strategies against the same market and buyer population."""

    config = config or SimulationConfig()
    strategies = list(strategies or default_strategies())
    market_rng, buyer_rng, valuation_rng, competitor_rng, signal_seed_rng, auction_seed_rng = (
        _rng_streams(config.seed)
    )
    houses = generate_market(config.resolved_market_config(), rng=market_rng)
    buyers = generate_buyers(config.resolved_buyer_config(), rng=buyer_rng)
    competitor_offers = {
        house.house_id: generate_competitor_offers(
            house,
            competitor_rng,
            sale_to_list_mean=config.competitor_sale_to_list_mean,
            sale_to_list_sigma=config.competitor_sale_to_list_sigma,
        )
        for house in houses
    }
    valuation_estimates = _shared_valuation_estimates(buyers, houses, valuation_rng)

    metric_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []

    for strategy_index, strategy in enumerate(strategies):
        skill_rng = np.random.default_rng(config.seed + 10_000 + strategy_index)
        skill_by_buyer = {buyer.buyer_id: strategy.sample_skill(skill_rng) for buyer in buyers}

        for buyer in buyers:
            metrics, events = run_single_buyer_strategy(
                buyer=buyer,
                houses=houses,
                competitor_offers=competitor_offers,
                valuation_estimates=valuation_estimates[buyer.buyer_id],
                strategy=strategy,
                skill=skill_by_buyer[buyer.buyer_id],
                config=config,
                signal_rng=np.random.default_rng(
                    int(signal_seed_rng.integers(0, np.iinfo(np.int32).max))
                ),
                decision_rng=np.random.default_rng(
                    config.seed + 20_000 + strategy_index * 100_000 + buyer.buyer_id
                ),
                auction_rng=np.random.default_rng(
                    int(auction_seed_rng.integers(0, np.iinfo(np.int32).max))
                ),
            )
            metric_rows.append(_metrics_to_row(metrics))
            event_rows.extend(events)

    return pd.DataFrame(metric_rows), pd.DataFrame(event_rows)


def run_single_buyer_strategy(
    *,
    buyer: Buyer,
    houses: list[House],
    competitor_offers: Mapping[int, list[Offer]],
    valuation_estimates: Mapping[int, float],
    strategy: BuyerAgentStrategy,
    skill: float,
    config: SimulationConfig,
    signal_rng: np.random.Generator,
    decision_rng: np.random.Generator,
    auction_rng: np.random.Generator,
) -> tuple[BuyerRunMetrics, list[dict[str, object]]]:
    """Run one buyer/strategy through the market."""

    auction = FirstPriceSealedBidAuction(tau=config.auction_tau)
    emotional_capital = buyer.emotional_capital
    cumulative_surplus = 0.0
    offers_made = 0
    wins = 0
    first_win_day: float | None = None
    overpayments: list[float] = []
    events: list[dict[str, object]] = []

    for houses_seen, house in enumerate(houses):
        if house.arrival_day > config.days:
            continue
        if config.stop_on_first_win and wins > 0:
            break
        if emotional_capital <= 0:
            events.append(
                {
                    "buyer_id": buyer.buyer_id,
                    "strategy": strategy.name.value,
                    "house_id": house.house_id,
                    "arrival_day": house.arrival_day,
                    "event_type": "disengaged",
                }
            )
            break

        listing = ListingView.from_house(house)
        signal = observe_listing_signal(
            house,
            skill=skill,
            rng=signal_rng,
            config=config.signal_config,
        )
        context = DecisionContext(
            buyer=buyer,
            listing=listing,
            signal=signal,
            estimated_private_value=valuation_estimates[house.house_id],
            houses_seen=houses_seen,
            search_config=config.search_config,
        )
        decision = strategy.decide(context, decision_rng)

        if not decision.should_offer or decision.offer is None:
            events.append(
                {
                    "buyer_id": buyer.buyer_id,
                    "strategy": strategy.name.value,
                    "house_id": house.house_id,
                    "arrival_day": house.arrival_day,
                    "event_type": "skipped",
                    "reason": decision.reason,
                    "estimated_private_value": valuation_estimates[house.house_id],
                    "true_private_value": buyer.latent_valuation(house),
                }
            )
            continue

        offers_made += 1
        buyer_offer = replace(decision.offer, buyer_id=f"{BUYER_OFFER_PREFIX}{buyer.buyer_id}")
        offers = [buyer_offer, *competitor_offers.get(house.house_id, [])]
        result = auction.run(house.seller, offers, auction_rng)
        did_win = result.winner is not None and result.winner.buyer_id == buyer_offer.buyer_id

        true_private_value = buyer.latent_valuation(house)
        realized_surplus = true_private_value - buyer_offer.price if did_win else 0.0
        if did_win:
            wins += 1
            cumulative_surplus += realized_surplus
            overpayments.append(buyer_offer.price - true_private_value)
            if first_win_day is None:
                first_win_day = house.arrival_day
        else:
            emotional_capital = max(0.0, emotional_capital - config.loss_emotional_cost)

        events.append(
            {
                "buyer_id": buyer.buyer_id,
                "strategy": strategy.name.value,
                "house_id": house.house_id,
                "arrival_day": house.arrival_day,
                "event_type": "offer",
                "observed_archetype": signal.observed_archetype.value,
                "estimated_n_competitors": signal.estimated_n_competitors,
                "true_n_competitors_for_diagnostic": house.n_competitors,
                "offer_price": buyer_offer.price,
                "winning_price": result.winning_price,
                "did_win": did_win,
                "true_private_value": true_private_value,
                "estimated_private_value": valuation_estimates[house.house_id],
                "realized_surplus": realized_surplus,
                "estimated_win_probability": decision.estimated_win_probability,
                "expected_surplus": decision.expected_surplus,
                "auction_winning_index": result.winning_index,
            }
        )

    metrics = BuyerRunMetrics(
        buyer_id=buyer.buyer_id,
        strategy=strategy.name,
        cumulative_surplus=float(cumulative_surplus),
        did_win=wins > 0,
        time_to_first_win=float(first_win_day if first_win_day is not None else config.days),
        offers_made=offers_made,
        wins=wins,
        win_rate_per_offer=float(wins / offers_made) if offers_made else 0.0,
        mean_overpayment_when_winning=float(np.mean(overpayments)) if overpayments else 0.0,
        emotional_capital_remaining=float(emotional_capital),
    )
    return metrics, events


def generate_competitor_offers(
    house: House,
    rng: np.random.Generator,
    sale_to_list_mean: float = 1.03,
    sale_to_list_sigma: float = 0.045,
) -> list[Offer]:
    """Generate non-focal buyer offers for a house."""

    if sale_to_list_mean <= 0:
        raise ValueError("sale_to_list_mean must be positive")
    if sale_to_list_sigma <= 0:
        raise ValueError("sale_to_list_sigma must be positive")

    offers = []
    for competitor_index in range(house.n_competitors):
        bid_ratio = float(
            np.clip(
                rng.lognormal(mean=np.log(sale_to_list_mean), sigma=sale_to_list_sigma),
                0.88,
                1.28,
            )
        )
        close_probability = float(np.clip(rng.normal(0.90, 0.07), 0.55, 0.995))
        contingency_strength = float(np.clip(rng.beta(3.0, 2.4), 0.0, 1.0))
        close_days = int(np.clip(np.rint(rng.normal(30.0, 8.0)), 10, 60))
        letter_quality = float(rng.beta(1.6, 3.2))
        latent_emotional_fit = float(rng.beta(1.5, 1.8))
        offers.append(
            Offer(
                buyer_id=f"{COMPETITOR_OFFER_PREFIX}{house.house_id}:{competitor_index}",
                price=house.list_price * bid_ratio,
                close_days=close_days,
                close_probability=close_probability,
                contingency_strength=contingency_strength,
                letter_quality=letter_quality,
                latent_emotional_fit=latent_emotional_fit,
            )
        )
    return offers


def summarize_metrics(metrics_frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-buyer metrics by strategy."""

    rows = []
    for strategy, frame in metrics_frame.groupby("strategy", sort=False):
        rows.append(
            {
                "strategy": strategy,
                "n_buyers": int(frame.shape[0]),
                "mean_cumulative_surplus": float(frame["cumulative_surplus"].mean()),
                "win_rate": float(frame["did_win"].mean()),
                "mean_time_to_first_win": float(frame["time_to_first_win"].mean()),
                "mean_offers_made": float(frame["offers_made"].mean()),
                "mean_win_rate_per_offer": float(frame["win_rate_per_offer"].mean()),
                "mean_overpayment_when_winning": float(
                    frame.loc[frame["did_win"], "mean_overpayment_when_winning"].mean()
                )
                if frame["did_win"].any()
                else 0.0,
                "mean_emotional_capital_remaining": float(
                    frame["emotional_capital_remaining"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _rng_streams(seed: int) -> tuple[np.random.Generator, ...]:
    seed_sequence = np.random.SeedSequence(seed)
    return tuple(np.random.default_rng(child) for child in seed_sequence.spawn(6))


def _shared_valuation_estimates(
    buyers: list[Buyer],
    houses: list[House],
    rng: np.random.Generator,
) -> dict[int, dict[int, float]]:
    estimates: dict[int, dict[int, float]] = {}
    for buyer in buyers:
        buyer_estimates = {}
        for houses_seen, house in enumerate(houses):
            buyer_estimates[house.house_id] = buyer.estimate_valuation(
                house,
                rng,
                houses_seen=houses_seen,
            )
        estimates[buyer.buyer_id] = buyer_estimates
    return estimates


def _metrics_to_row(metrics: BuyerRunMetrics) -> dict[str, object]:
    return {
        "buyer_id": metrics.buyer_id,
        "strategy": metrics.strategy.value,
        "cumulative_surplus": metrics.cumulative_surplus,
        "did_win": metrics.did_win,
        "time_to_first_win": metrics.time_to_first_win,
        "offers_made": metrics.offers_made,
        "wins": metrics.wins,
        "win_rate_per_offer": metrics.win_rate_per_offer,
        "mean_overpayment_when_winning": metrics.mean_overpayment_when_winning,
        "emotional_capital_remaining": metrics.emotional_capital_remaining,
    }
