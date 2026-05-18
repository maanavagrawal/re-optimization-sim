import numpy as np

from sim.market import MarketConfig, generate_market, market_calibration_summary
from sim.sellers import SellerArchetype


def test_market_generation_is_reproducible_with_seed() -> None:
    config = MarketConfig(n_houses=25)

    first = generate_market(config, seed=123)
    second = generate_market(config, seed=123)

    assert [house.arrival_day for house in first] == [house.arrival_day for house in second]
    assert [house.list_price for house in first] == [house.list_price for house in second]
    assert [house.seller.archetype for house in first] == [house.seller.archetype for house in second]


def test_market_generator_tracks_calibration_targets_at_scale() -> None:
    config = MarketConfig(n_houses=8_000)
    houses = generate_market(config, seed=42)
    summary = market_calibration_summary(houses)

    assert len(houses) == config.n_houses
    assert min(house.arrival_day for house in houses) >= 0
    assert max(house.arrival_day for house in houses) <= config.days
    assert 1.02 <= summary["median_value_to_list_ratio"] <= 1.04
    assert 0.43 <= summary["p_multiple_offers"] <= 0.47
    assert 4.0 <= summary["mean_competitors_given_multiple"] <= 4.4


def test_market_draws_all_seller_archetypes_from_prior() -> None:
    config = MarketConfig(n_houses=5_000)
    houses = generate_market(config, seed=7)
    archetypes = [house.seller.archetype for house in houses]

    for archetype in SellerArchetype:
        assert archetype in archetypes

    price_max_share = np.mean([archetype == SellerArchetype.PRICE_MAX for archetype in archetypes])
    distressed_share = np.mean([archetype == SellerArchetype.DISTRESSED for archetype in archetypes])
    assert 0.32 <= price_max_share <= 0.38
    assert 0.035 <= distressed_share <= 0.065
