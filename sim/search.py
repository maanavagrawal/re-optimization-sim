"""House-search and winnability helpers."""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, log, sqrt
from typing import Iterable

import numpy as np

from sim.market import House, HouseFeatures


@dataclass(frozen=True)
class ListingView:
    """Public listing facts exposed to buyer strategies."""

    house_id: int
    arrival_day: float
    list_price: float
    features: HouseFeatures

    @classmethod
    def from_house(cls, house: House) -> "ListingView":
        return cls(
            house_id=house.house_id,
            arrival_day=house.arrival_day,
            list_price=house.list_price,
            features=house.features,
        )


@dataclass(frozen=True)
class SearchConfig:
    """Observable search and competitor-bid assumptions."""

    recent_sale_to_list_ratio: float = 1.03
    competitor_bid_sigma: float = 0.045
    winnability_threshold: float = 0.18

    def __post_init__(self) -> None:
        if self.recent_sale_to_list_ratio <= 0:
            raise ValueError("recent_sale_to_list_ratio must be positive")
        if self.competitor_bid_sigma <= 0:
            raise ValueError("competitor_bid_sigma must be positive")
        if not 0 <= self.winnability_threshold <= 1:
            raise ValueError("winnability_threshold must be in [0, 1]")


def passes_naive_search(listing: ListingView, budget: float) -> bool:
    """Naive buyers consider listings at or below budget."""

    _validate_budget(budget)
    return listing.list_price <= budget


def passes_experienced_search(listing: ListingView, budget: float) -> bool:
    """Experienced buyers leave budget headroom for over-list bidding."""

    _validate_budget(budget)
    return listing.list_price <= budget * 0.95


def passes_winnability_search(
    listing: ListingView,
    budget: float,
    estimated_n_competitors: int,
    config: SearchConfig | None = None,
) -> bool:
    """FULL_SYSTEM considers listings where max-budget win probability clears threshold."""

    config = config or SearchConfig()
    return (
        passes_naive_search(listing, budget)
        and estimate_win_probability_at_bid(
            bid=budget,
            listing=listing,
            estimated_n_competitors=estimated_n_competitors,
            config=config,
        )
        >= config.winnability_threshold
    )


def filter_listings(
    listings: Iterable[ListingView],
    budget: float,
    mode: str,
    estimated_n_competitors: int = 0,
    config: SearchConfig | None = None,
) -> list[ListingView]:
    """Filter listings by one of the supported search policies."""

    if mode == "naive":
        return [listing for listing in listings if passes_naive_search(listing, budget)]
    if mode == "experienced":
        return [listing for listing in listings if passes_experienced_search(listing, budget)]
    if mode == "winnability":
        return [
            listing
            for listing in listings
            if passes_winnability_search(
                listing,
                budget=budget,
                estimated_n_competitors=estimated_n_competitors,
                config=config,
            )
        ]
    raise ValueError(f"unknown search mode: {mode}")


def estimate_win_probability_at_bid(
    *,
    bid: float,
    listing: ListingView,
    estimated_n_competitors: int,
    config: SearchConfig | None = None,
) -> float:
    """Estimate probability a bid beats competitor bids.

    Competitor bids are modeled as independent lognormal sale-to-list ratios.
    This is a search/offer-construction proxy, not the ground-truth auction.
    """

    if bid <= 0:
        raise ValueError("bid must be positive")
    if estimated_n_competitors < 0:
        raise ValueError("estimated_n_competitors cannot be negative")

    config = config or SearchConfig()
    if estimated_n_competitors == 0:
        return 1.0
    if bid <= 0 or listing.list_price <= 0:
        return 0.0

    bid_ratio = max(bid / listing.list_price, 1e-9)
    z_score = (log(bid_ratio) - log(config.recent_sale_to_list_ratio)) / config.competitor_bid_sigma
    single_competitor_cdf = _standard_normal_cdf(z_score)
    return float(np.clip(single_competitor_cdf**estimated_n_competitors, 0.0, 1.0))


def estimate_required_bid_for_win_probability(
    *,
    listing: ListingView,
    estimated_n_competitors: int,
    target_probability: float,
    config: SearchConfig | None = None,
) -> float:
    """Numerically estimate the bid required to reach a target win probability."""

    if not 0 <= target_probability <= 1:
        raise ValueError("target_probability must be in [0, 1]")
    if estimated_n_competitors < 0:
        raise ValueError("estimated_n_competitors cannot be negative")
    config = config or SearchConfig()
    if estimated_n_competitors == 0:
        return listing.list_price

    lower = listing.list_price * 0.80
    upper = listing.list_price * 1.40
    for _ in range(48):
        midpoint = (lower + upper) / 2.0
        probability = estimate_win_probability_at_bid(
            bid=midpoint,
            listing=listing,
            estimated_n_competitors=estimated_n_competitors,
            config=config,
        )
        if probability < target_probability:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def _standard_normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _validate_budget(budget: float) -> None:
    if budget <= 0:
        raise ValueError("budget must be positive")

