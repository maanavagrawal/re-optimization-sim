"""Buyer-agent search and offer strategies."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

import numpy as np
from scipy.special import expit

from sim.buyers import Buyer
from sim.search import (
    ListingView,
    SearchConfig,
    estimate_win_probability_at_bid,
    passes_experienced_search,
    passes_naive_search,
    passes_winnability_search,
)
from sim.sellers import DEFAULT_ARCHETYPE_PRIOR, Offer, SellerArchetype
from sim.signals import ListingAgentSignal, posterior_from_signal


class StrategyName(str, Enum):
    NAIVE = "naive"
    EXPERIENCED = "experienced"
    BID_OPTIMIZED = "bid_optimized"
    FULL_SYSTEM = "full_system"
    FULL_NO_WINNABILITY = "full_no_winnability"
    FULL_NO_BAYES = "full_no_bayes"
    FULL_NO_BID_OPT = "full_no_bid_opt"
    FULL_DEGRADED_SIGNAL = "full_degraded_signal"


@dataclass(frozen=True)
class DecisionContext:
    """Inputs a strategy may use when deciding whether and how to bid."""

    buyer: Buyer
    listing: ListingView
    signal: ListingAgentSignal
    estimated_private_value: float
    houses_seen: int = 0
    search_config: SearchConfig = SearchConfig()
    archetype_prior: Mapping[SellerArchetype, float] | None = None

    def __post_init__(self) -> None:
        if self.estimated_private_value <= 0:
            raise ValueError("estimated_private_value must be positive")
        if self.houses_seen < 0:
            raise ValueError("houses_seen cannot be negative")
        if self.signal.house_id != self.listing.house_id:
            raise ValueError("signal must correspond to listing")


@dataclass(frozen=True)
class StrategyDecision:
    """One strategy's search and offer decision for a listing."""

    strategy: StrategyName
    should_offer: bool
    offer: Offer | None
    estimated_win_probability: float
    expected_surplus: float
    reason: str


@dataclass(frozen=True)
class StrategyConfig:
    """Shared strategy tuning knobs."""

    bid_grid_size: int = 41
    full_system_grid_size: int = 31
    max_bid_to_value_markup: float = 0.04
    max_bid_to_list_ratio: float = 1.22
    seller_fit_tau: float = 0.012

    def __post_init__(self) -> None:
        if self.bid_grid_size < 2:
            raise ValueError("bid_grid_size must be at least 2")
        if self.full_system_grid_size < 2:
            raise ValueError("full_system_grid_size must be at least 2")
        if self.max_bid_to_value_markup < 0:
            raise ValueError("max_bid_to_value_markup cannot be negative")
        if self.max_bid_to_list_ratio <= 0:
            raise ValueError("max_bid_to_list_ratio must be positive")
        if self.seller_fit_tau <= 0:
            raise ValueError("seller_fit_tau must be positive")


class BuyerAgentStrategy:
    """Base class for strategy-specific search and bid construction."""

    name: StrategyName

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config = config or StrategyConfig()

    def sample_skill(self, rng: np.random.Generator) -> float:
        raise NotImplementedError

    def should_consider(self, context: DecisionContext) -> bool:
        raise NotImplementedError

    def make_offer(self, context: DecisionContext, rng: np.random.Generator) -> Offer:
        raise NotImplementedError

    def decide(self, context: DecisionContext, rng: np.random.Generator) -> StrategyDecision:
        if not self.should_consider(context):
            return StrategyDecision(
                strategy=self.name,
                should_offer=False,
                offer=None,
                estimated_win_probability=0.0,
                expected_surplus=0.0,
                reason="filtered_by_search",
            )

        offer = self.make_offer(context, rng)
        win_probability = estimate_win_probability_at_bid(
            bid=offer.price,
            listing=context.listing,
            estimated_n_competitors=context.signal.estimated_n_competitors,
            config=context.search_config,
        )
        expected_surplus = (context.estimated_private_value - offer.price) * win_probability
        return StrategyDecision(
            strategy=self.name,
            should_offer=True,
            offer=offer,
            estimated_win_probability=win_probability,
            expected_surplus=float(expected_surplus),
            reason="offer_constructed",
        )


class NaiveStrategy(BuyerAgentStrategy):
    name = StrategyName.NAIVE

    def sample_skill(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(0.1, 0.4))

    def should_consider(self, context: DecisionContext) -> bool:
        return passes_naive_search(context.listing, context.buyer.budget)

    def make_offer(self, context: DecisionContext, rng: np.random.Generator) -> Offer:
        price = min(context.buyer.budget, context.listing.list_price * 1.02)
        return _offer_for_context(
            context,
            price=price,
            close_days=30,
            close_probability=0.90,
            contingency_strength=0.50,
            letter_quality=0.0,
        )


class ExperiencedStrategy(BuyerAgentStrategy):
    name = StrategyName.EXPERIENCED

    def sample_skill(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(0.4, 0.8))

    def should_consider(self, context: DecisionContext) -> bool:
        return passes_experienced_search(context.listing, context.buyer.budget)

    def make_offer(self, context: DecisionContext, rng: np.random.Generator) -> Offer:
        price = _experienced_bid_price(context)
        close_days, close_probability, contingency_strength, letter_quality = _experienced_terms(
            context
        )
        return _offer_for_context(
            context,
            price=price,
            close_days=close_days,
            close_probability=close_probability,
            contingency_strength=contingency_strength,
            letter_quality=letter_quality,
        )


class BidOptimizedStrategy(ExperiencedStrategy):
    name = StrategyName.BID_OPTIMIZED

    def make_offer(self, context: DecisionContext, rng: np.random.Generator) -> Offer:
        lower, upper = _bid_bounds(context, self.config)
        prices = np.linspace(lower, upper, self.config.bid_grid_size)
        best_price = float(prices[0])
        best_surplus = -np.inf

        for price in prices:
            win_probability = estimate_win_probability_at_bid(
                bid=float(price),
                listing=context.listing,
                estimated_n_competitors=context.signal.estimated_n_competitors,
                config=context.search_config,
            )
            surplus = (context.estimated_private_value - float(price)) * win_probability
            if surplus > best_surplus:
                best_surplus = float(surplus)
                best_price = float(price)

        close_days, close_probability, contingency_strength, letter_quality = _experienced_terms(
            context
        )
        return _offer_for_context(
            context,
            price=best_price,
            close_days=close_days,
            close_probability=close_probability,
            contingency_strength=contingency_strength,
            letter_quality=letter_quality,
        )


class FullSystemStrategy(BuyerAgentStrategy):
    name = StrategyName.FULL_SYSTEM

    def sample_skill(self, rng: np.random.Generator) -> float:
        return 0.85

    def posterior(self, context: DecisionContext) -> Mapping[SellerArchetype, float]:
        return posterior_from_signal(
            context.signal,
            prior=context.archetype_prior or DEFAULT_ARCHETYPE_PRIOR,
        )

    def should_consider(self, context: DecisionContext) -> bool:
        return passes_winnability_search(
            context.listing,
            budget=context.buyer.budget,
            estimated_n_competitors=context.signal.estimated_n_competitors,
            config=context.search_config,
        )

    def make_offer(self, context: DecisionContext, rng: np.random.Generator) -> Offer:
        posterior = self.posterior(context)
        lower, upper = _bid_bounds(context, self.config)
        prices = np.linspace(lower, upper, self.config.full_system_grid_size)
        term_grid = _full_system_term_grid(posterior)
        best_offer: Offer | None = None
        best_surplus = -np.inf

        for price in prices:
            for close_days, close_probability, contingency_strength, letter_quality in term_grid:
                offer = _offer_for_context(
                    context,
                    price=float(price),
                    close_days=close_days,
                    close_probability=close_probability,
                    contingency_strength=contingency_strength,
                    letter_quality=letter_quality,
                )
                win_probability = _full_system_win_probability(
                    context=context,
                    offer=offer,
                    posterior=posterior,
                    config=self.config,
                )
                surplus = (context.estimated_private_value - offer.price) * win_probability
                if surplus > best_surplus:
                    best_surplus = float(surplus)
                    best_offer = offer

        if best_offer is None:
            raise RuntimeError("full-system offer grid unexpectedly empty")
        return best_offer

    def decide(self, context: DecisionContext, rng: np.random.Generator) -> StrategyDecision:
        if not self.should_consider(context):
            return StrategyDecision(
                strategy=self.name,
                should_offer=False,
                offer=None,
                estimated_win_probability=0.0,
                expected_surplus=0.0,
                reason="filtered_by_winnability",
            )

        posterior = self.posterior(context)
        offer = self.make_offer(context, rng)
        win_probability = _full_system_win_probability(
            context=context,
            offer=offer,
            posterior=posterior,
            config=self.config,
        )
        expected_surplus = (context.estimated_private_value - offer.price) * win_probability
        return StrategyDecision(
            strategy=self.name,
            should_offer=True,
            offer=offer,
            estimated_win_probability=float(win_probability),
            expected_surplus=float(expected_surplus),
            reason="posterior_expected_surplus_optimized",
        )


class FullSystemNoWinnabilityStrategy(FullSystemStrategy):
    """FULL_SYSTEM ablation using experienced search instead of winnability filtering."""

    name = StrategyName.FULL_NO_WINNABILITY

    def should_consider(self, context: DecisionContext) -> bool:
        return passes_experienced_search(context.listing, context.buyer.budget)


class FullSystemNoBayesStrategy(FullSystemStrategy):
    """FULL_SYSTEM ablation using the modal observed archetype instead of Bayesian inference."""

    name = StrategyName.FULL_NO_BAYES

    def posterior(self, context: DecisionContext) -> Mapping[SellerArchetype, float]:
        return {
            archetype: 1.0 if archetype == context.signal.observed_archetype else 0.0
            for archetype in SellerArchetype
        }


class FullSystemNoBidOptimizationStrategy(FullSystemStrategy):
    """FULL_SYSTEM ablation using experienced bid/term construction."""

    name = StrategyName.FULL_NO_BID_OPT

    def make_offer(self, context: DecisionContext, rng: np.random.Generator) -> Offer:
        return ExperiencedStrategy(self.config).make_offer(context, rng)


class FullSystemDegradedSignalStrategy(FullSystemStrategy):
    """FULL_SYSTEM ablation with degraded listing-agent signal quality."""

    name = StrategyName.FULL_DEGRADED_SIGNAL

    def sample_skill(self, rng: np.random.Generator) -> float:
        return 0.55


class FixedSkillFullSystemStrategy(FullSystemStrategy):
    """FULL_SYSTEM with caller-specified signal skill for sensitivity sweeps."""

    def __init__(self, skill: float, config: StrategyConfig | None = None) -> None:
        if not 0 <= skill <= 1:
            raise ValueError("skill must be in [0, 1]")
        super().__init__(config)
        self.skill = skill

    def sample_skill(self, rng: np.random.Generator) -> float:
        return self.skill


def default_strategies(config: StrategyConfig | None = None) -> list[BuyerAgentStrategy]:
    return [
        NaiveStrategy(config),
        ExperiencedStrategy(config),
        BidOptimizedStrategy(config),
        FullSystemStrategy(config),
    ]


def ablation_strategies(config: StrategyConfig | None = None) -> list[BuyerAgentStrategy]:
    return [
        FullSystemStrategy(config),
        FullSystemNoWinnabilityStrategy(config),
        FullSystemNoBayesStrategy(config),
        FullSystemNoBidOptimizationStrategy(config),
        FullSystemDegradedSignalStrategy(config),
    ]


def strategy_by_name(
    name: StrategyName | str,
    config: StrategyConfig | None = None,
) -> BuyerAgentStrategy:
    strategy_name = StrategyName(name)
    if strategy_name == StrategyName.NAIVE:
        return NaiveStrategy(config)
    if strategy_name == StrategyName.EXPERIENCED:
        return ExperiencedStrategy(config)
    if strategy_name == StrategyName.BID_OPTIMIZED:
        return BidOptimizedStrategy(config)
    if strategy_name == StrategyName.FULL_SYSTEM:
        return FullSystemStrategy(config)
    if strategy_name == StrategyName.FULL_NO_WINNABILITY:
        return FullSystemNoWinnabilityStrategy(config)
    if strategy_name == StrategyName.FULL_NO_BAYES:
        return FullSystemNoBayesStrategy(config)
    if strategy_name == StrategyName.FULL_NO_BID_OPT:
        return FullSystemNoBidOptimizationStrategy(config)
    if strategy_name == StrategyName.FULL_DEGRADED_SIGNAL:
        return FullSystemDegradedSignalStrategy(config)
    raise ValueError(f"unknown strategy: {name}")


def _experienced_bid_price(context: DecisionContext) -> float:
    competition_adjustment = 0.0025 * min(context.signal.estimated_n_competitors, 8)
    target_ratio = max(1.0, context.search_config.recent_sale_to_list_ratio)
    target_price = context.listing.list_price * (target_ratio + competition_adjustment)
    value_cap = context.estimated_private_value * (1.0 + 0.015 * context.buyer.risk_preference)
    return float(min(context.buyer.budget, value_cap, target_price))


def _experienced_terms(context: DecisionContext) -> tuple[int, float, float, float]:
    observed = context.signal.observed_archetype
    close_days = 30
    close_probability = 0.92
    contingency_strength = 0.65
    letter_quality = 0.10

    if observed in {SellerArchetype.SPEED, SellerArchetype.DISTRESSED}:
        close_days = 21
        close_probability += 0.02
    if observed == SellerArchetype.CERTAINTY:
        close_probability += 0.04
        contingency_strength += 0.18
    if observed == SellerArchetype.EMOTIONAL:
        letter_quality = 0.45

    return (
        close_days,
        float(np.clip(close_probability, 0.0, 1.0)),
        float(np.clip(contingency_strength, 0.0, 1.0)),
        letter_quality,
    )


def _bid_bounds(context: DecisionContext, config: StrategyConfig) -> tuple[float, float]:
    lower = max(context.listing.list_price * 0.98, context.signal.estimated_price_floor * 0.985)
    upper = min(
        context.buyer.budget,
        context.estimated_private_value * (1.0 + config.max_bid_to_value_markup),
        context.listing.list_price * config.max_bid_to_list_ratio,
    )
    if upper < lower:
        lower = upper
    return float(lower), float(upper)


def _full_system_term_grid(
    posterior: Mapping[SellerArchetype, float],
) -> list[tuple[int, float, float, float]]:
    speed_mass = posterior.get(SellerArchetype.SPEED, 0.0) + posterior.get(
        SellerArchetype.DISTRESSED, 0.0
    )
    certainty_mass = posterior.get(SellerArchetype.CERTAINTY, 0.0)
    emotional_mass = posterior.get(SellerArchetype.EMOTIONAL, 0.0)

    close_days_options = [14, 21, 30] if speed_mass >= 0.20 else [21, 30, 40]
    close_probability_options = [0.92, 0.96, 0.99] if certainty_mass >= 0.20 else [0.88, 0.94, 0.98]
    contingency_options = [0.65, 0.85, 1.0] if certainty_mass >= 0.20 else [0.35, 0.65, 0.90]
    letter_options = [0.0, 0.55, 1.0] if emotional_mass >= 0.12 else [0.0, 0.35]

    return [
        (close_days, close_probability, contingency_strength, letter_quality)
        for close_days in close_days_options
        for close_probability in close_probability_options
        for contingency_strength in contingency_options
        for letter_quality in letter_options
    ]


def _full_system_win_probability(
    *,
    context: DecisionContext,
    offer: Offer,
    posterior: Mapping[SellerArchetype, float],
    config: StrategyConfig,
) -> float:
    competition_probability = estimate_win_probability_at_bid(
        bid=offer.price,
        listing=context.listing,
        estimated_n_competitors=context.signal.estimated_n_competitors,
        config=context.search_config,
    )
    seller_fit_probability = _expected_seller_fit_probability(
        context=context,
        offer=offer,
        posterior=posterior,
        config=config,
    )
    return float(np.clip(competition_probability * seller_fit_probability, 0.0, 1.0))


def _expected_seller_fit_probability(
    *,
    context: DecisionContext,
    offer: Offer,
    posterior: Mapping[SellerArchetype, float],
    config: StrategyConfig,
) -> float:
    benchmark = Offer(
        buyer_id="benchmark",
        price=context.listing.list_price * context.search_config.recent_sale_to_list_ratio,
        close_days=30,
        close_probability=0.90,
        contingency_strength=0.50,
        letter_quality=0.10,
    )
    total = 0.0
    for archetype, probability in posterior.items():
        candidate_utility = _estimated_archetype_utility(context, offer, archetype)
        benchmark_utility = _estimated_archetype_utility(context, benchmark, archetype)
        if not np.isfinite(candidate_utility):
            candidate_probability = 0.0
        else:
            candidate_probability = float(
                expit((candidate_utility - benchmark_utility) / config.seller_fit_tau)
            )
        total += float(probability) * candidate_probability
    return float(np.clip(total, 0.0, 1.0))


def _estimated_archetype_utility(
    context: DecisionContext,
    offer: Offer,
    archetype: SellerArchetype,
) -> float:
    price_ratio = offer.price / context.listing.list_price

    if archetype == SellerArchetype.PRICE_MAX:
        return price_ratio - 0.018 * (1.0 - offer.close_probability) ** 2
    if archetype == SellerArchetype.SPEED:
        close_miss = (offer.close_days - 18) / 30.0
        return price_ratio - 0.075 * close_miss**2 + 0.010 * offer.close_probability
    if archetype == SellerArchetype.CERTAINTY:
        return price_ratio * offer.close_probability**2.35 * (0.96 + 0.04 * offer.contingency_strength)
    if archetype == SellerArchetype.EMOTIONAL:
        return price_ratio + 0.055 * offer.letter_quality + 0.004 * offer.close_probability
    if archetype == SellerArchetype.DISTRESSED:
        if offer.price < context.signal.estimated_price_floor:
            return -np.inf
        close_delay = max(0.0, (offer.close_days - 14) / 30.0)
        floor_clearance = 0.012 * (
            (offer.price - context.signal.estimated_price_floor) / context.listing.list_price
        )
        return price_ratio + 0.025 * offer.close_probability + floor_clearance - 0.085 * close_delay
    raise ValueError(f"unknown archetype: {archetype}")


def _offer_for_context(
    context: DecisionContext,
    *,
    price: float,
    close_days: int,
    close_probability: float,
    contingency_strength: float,
    letter_quality: float,
) -> Offer:
    bounded_price = float(np.clip(price, 1.0, context.buyer.budget))
    return Offer(
        buyer_id=str(context.buyer.buyer_id),
        price=bounded_price,
        close_days=close_days,
        close_probability=float(np.clip(close_probability, 0.0, 1.0)),
        contingency_strength=float(np.clip(contingency_strength, 0.0, 1.0)),
        letter_quality=float(np.clip(letter_quality, 0.0, 1.0)),
        latent_emotional_fit=0.0,
    )
