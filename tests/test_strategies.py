import dataclasses

import numpy as np

from sim.buyers import BuyerPopulationConfig, generate_buyers
from sim.market import generate_market
from sim.search import ListingView, SearchConfig
from sim.sellers import SellerArchetype
from sim.signals import observe_listing_signal
from sim.strategies import (
    BidOptimizedStrategy,
    DecisionContext,
    ExperiencedStrategy,
    FullSystemStrategy,
    NaiveStrategy,
    StrategyName,
    default_strategies,
)


def _context(seed: int = 21) -> DecisionContext:
    house = generate_market(seed=seed)[0]
    buyer = generate_buyers(BuyerPopulationConfig(n_buyers=1), seed=seed + 1)[0]
    listing = ListingView.from_house(house)
    signal = observe_listing_signal(house, skill=0.85, rng=np.random.default_rng(seed + 2))
    estimated_private_value = min(buyer.budget * 1.10, listing.list_price * 1.12)
    return DecisionContext(
        buyer=buyer,
        listing=listing,
        signal=signal,
        estimated_private_value=estimated_private_value,
        search_config=SearchConfig(winnability_threshold=0.05),
    )


def test_strategy_skill_ranges_match_spec() -> None:
    rng = np.random.default_rng(123)

    naive = [NaiveStrategy().sample_skill(rng) for _ in range(100)]
    experienced = [ExperiencedStrategy().sample_skill(rng) for _ in range(100)]
    bid_optimized = [BidOptimizedStrategy().sample_skill(rng) for _ in range(100)]
    full_system = [FullSystemStrategy().sample_skill(rng) for _ in range(20)]

    assert all(0.1 <= skill <= 0.4 for skill in naive)
    assert all(0.4 <= skill <= 0.8 for skill in experienced)
    assert all(0.4 <= skill <= 0.8 for skill in bid_optimized)
    assert set(full_system) == {0.85}


def test_strategies_return_budget_valid_offers_without_latent_emotional_fit() -> None:
    context = _context()
    rng = np.random.default_rng(10)

    for strategy in default_strategies():
        decision = strategy.decide(context, rng)
        if not decision.should_offer:
            continue
        assert decision.offer is not None
        assert decision.offer.price <= context.buyer.budget
        assert decision.offer.price > 0
        assert decision.offer.latent_emotional_fit == 0.0
        assert 0 <= decision.estimated_win_probability <= 1


def test_naive_and_experienced_search_differ_on_headroom() -> None:
    context = _context()
    tight_budget_context = dataclasses.replace(
        context,
        buyer=dataclasses.replace(context.buyer, budget=context.listing.list_price / 0.97),
    )

    assert NaiveStrategy().should_consider(tight_budget_context)
    assert not ExperiencedStrategy().should_consider(tight_budget_context)
    assert not BidOptimizedStrategy().should_consider(tight_budget_context)


def test_bid_optimized_uses_experienced_search_but_changes_price() -> None:
    context = _context()
    rng = np.random.default_rng(20)

    experienced_decision = ExperiencedStrategy().decide(context, rng)
    optimized_decision = BidOptimizedStrategy().decide(context, rng)

    assert experienced_decision.should_offer == optimized_decision.should_offer
    if optimized_decision.should_offer:
        assert optimized_decision.offer is not None
        assert experienced_decision.offer is not None
        assert optimized_decision.offer.price != experienced_decision.offer.price


def test_full_system_filters_unwinnable_searches() -> None:
    context = _context()
    unwinnable_context = dataclasses.replace(
        context,
        signal=dataclasses.replace(context.signal, estimated_n_competitors=25),
        buyer=dataclasses.replace(context.buyer, budget=context.listing.list_price * 1.01),
        search_config=SearchConfig(winnability_threshold=0.80),
    )

    decision = FullSystemStrategy().decide(unwinnable_context, np.random.default_rng(30))

    assert not decision.should_offer
    assert decision.strategy == StrategyName.FULL_SYSTEM
    assert decision.reason == "filtered_by_winnability"


def test_full_system_terms_respond_to_observed_archetype_signal() -> None:
    context = _context()
    strategy = FullSystemStrategy()
    rng = np.random.default_rng(40)

    price_context = dataclasses.replace(
        context,
        signal=dataclasses.replace(
            context.signal,
            observed_archetype=SellerArchetype.PRICE_MAX,
            estimated_n_competitors=2,
        ),
    )
    speed_context = dataclasses.replace(
        context,
        signal=dataclasses.replace(
            context.signal,
            observed_archetype=SellerArchetype.SPEED,
            estimated_n_competitors=2,
        ),
    )
    certainty_context = dataclasses.replace(
        context,
        signal=dataclasses.replace(
            context.signal,
            observed_archetype=SellerArchetype.CERTAINTY,
            estimated_n_competitors=2,
        ),
    )
    emotional_context = dataclasses.replace(
        context,
        signal=dataclasses.replace(
            context.signal,
            observed_archetype=SellerArchetype.EMOTIONAL,
            estimated_n_competitors=2,
        ),
    )

    price_offer = strategy.make_offer(price_context, rng)
    speed_offer = strategy.make_offer(speed_context, rng)
    certainty_offer = strategy.make_offer(certainty_context, rng)
    emotional_offer = strategy.make_offer(emotional_context, rng)

    assert speed_offer.close_days <= price_offer.close_days
    assert certainty_offer.close_probability >= price_offer.close_probability
    assert certainty_offer.contingency_strength >= price_offer.contingency_strength
    assert emotional_offer.letter_quality >= price_offer.letter_quality
