import numpy as np

from sim.market import generate_market
from sim.search import (
    ListingView,
    SearchConfig,
    estimate_required_bid_for_win_probability,
    estimate_win_probability_at_bid,
    passes_experienced_search,
    passes_naive_search,
    passes_winnability_search,
)


def test_listing_view_strips_private_market_fields() -> None:
    house = generate_market(seed=12)[0]
    listing = ListingView.from_house(house)

    assert listing.house_id == house.house_id
    assert listing.list_price == house.list_price
    assert not hasattr(listing, "seller")
    assert not hasattr(listing, "n_competitors")
    assert not hasattr(listing, "market_value")


def test_search_filters_match_strategy_descriptions() -> None:
    listing = ListingView.from_house(generate_market(seed=13)[0])
    budget = listing.list_price / 0.97

    assert passes_naive_search(listing, budget)
    assert not passes_experienced_search(listing, budget)


def test_win_probability_increases_with_bid_and_decreases_with_competition() -> None:
    listing = ListingView.from_house(generate_market(seed=14)[0])
    config = SearchConfig()

    low_bid = estimate_win_probability_at_bid(
        bid=listing.list_price,
        listing=listing,
        estimated_n_competitors=4,
        config=config,
    )
    high_bid = estimate_win_probability_at_bid(
        bid=listing.list_price * 1.10,
        listing=listing,
        estimated_n_competitors=4,
        config=config,
    )
    crowded = estimate_win_probability_at_bid(
        bid=listing.list_price * 1.10,
        listing=listing,
        estimated_n_competitors=8,
        config=config,
    )

    assert low_bid < high_bid
    assert crowded < high_bid


def test_required_bid_reaches_target_probability() -> None:
    listing = ListingView.from_house(generate_market(seed=15)[0])
    config = SearchConfig()
    required_bid = estimate_required_bid_for_win_probability(
        listing=listing,
        estimated_n_competitors=4,
        target_probability=0.65,
        config=config,
    )

    probability = estimate_win_probability_at_bid(
        bid=required_bid,
        listing=listing,
        estimated_n_competitors=4,
        config=config,
    )

    assert np.isclose(probability, 0.65, atol=0.01)


def test_winnability_filter_rejects_overheated_listing() -> None:
    listing = ListingView.from_house(generate_market(seed=16)[0])
    budget = listing.list_price * 1.03
    config = SearchConfig(winnability_threshold=0.50)

    assert not passes_winnability_search(
        listing,
        budget=budget,
        estimated_n_competitors=10,
        config=config,
    )

