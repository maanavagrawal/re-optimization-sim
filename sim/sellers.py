"""Seller archetypes and utility functions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite

import numpy as np


class SellerArchetype(str, Enum):
    """Latent seller preference classes used by the auction model."""

    PRICE_MAX = "price_max"
    SPEED = "speed"
    CERTAINTY = "certainty"
    EMOTIONAL = "emotional"
    DISTRESSED = "distressed"


DEFAULT_ARCHETYPE_PRIOR: dict[SellerArchetype, float] = {
    SellerArchetype.PRICE_MAX: 0.35,
    SellerArchetype.SPEED: 0.20,
    SellerArchetype.CERTAINTY: 0.25,
    SellerArchetype.EMOTIONAL: 0.15,
    SellerArchetype.DISTRESSED: 0.05,
}


@dataclass(frozen=True)
class Offer:
    """A sealed offer as evaluated by a seller.

    The latent_emotional_fit field is intentionally not something a buyer
    strategy can infer from listing-agent calls. It represents idiosyncratic
    seller-buyer fit that keeps emotional sellers only partially modelable.
    """

    buyer_id: str
    price: float
    close_days: int = 30
    close_probability: float = 0.90
    contingency_strength: float = 0.50
    letter_quality: float = 0.0
    latent_emotional_fit: float = 0.0

    def __post_init__(self) -> None:
        if self.price <= 0:
            raise ValueError("offer price must be positive")
        if self.close_days <= 0:
            raise ValueError("close_days must be positive")
        _validate_unit_interval("close_probability", self.close_probability)
        _validate_unit_interval("contingency_strength", self.contingency_strength)
        _validate_unit_interval("letter_quality", self.letter_quality)


@dataclass(frozen=True)
class Seller:
    """A seller with one latent archetype and archetype-specific parameters."""

    archetype: SellerArchetype
    list_price: float
    market_value: float
    price_floor: float
    target_close_days: int = 30
    risk_penalty: float = 0.020
    urgency: float = 0.030
    certainty_beta: float = 2.25
    emotional_weight: float = 0.060
    idiosyncratic_weight: float = 0.035
    contingency_penalty: float = 0.010
    metadata: dict[str, float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.list_price <= 0:
            raise ValueError("list_price must be positive")
        if self.market_value <= 0:
            raise ValueError("market_value must be positive")
        if self.price_floor <= 0:
            raise ValueError("price_floor must be positive")
        if self.target_close_days <= 0:
            raise ValueError("target_close_days must be positive")
        if self.certainty_beta <= 1:
            raise ValueError("certainty_beta must be greater than one")

    def utility(self, offer: Offer) -> float:
        """Return this seller's latent utility for an offer.

        Utilities are normalized around list price. A 0.01 difference is
        roughly equivalent to one percentage point of list price.
        """

        if self.archetype == SellerArchetype.PRICE_MAX:
            return self._price_max_utility(offer)
        if self.archetype == SellerArchetype.SPEED:
            return self._speed_utility(offer)
        if self.archetype == SellerArchetype.CERTAINTY:
            return self._certainty_utility(offer)
        if self.archetype == SellerArchetype.EMOTIONAL:
            return self._emotional_utility(offer)
        if self.archetype == SellerArchetype.DISTRESSED:
            return self._distressed_utility(offer)
        raise ValueError(f"unsupported seller archetype: {self.archetype}")

    def _price_ratio(self, offer: Offer) -> float:
        return offer.price / self.list_price

    def _price_max_utility(self, offer: Offer) -> float:
        risk_cost = self.risk_penalty * (1.0 - offer.close_probability) ** 2
        contingency_cost = self.contingency_penalty * (1.0 - offer.contingency_strength)
        return self._price_ratio(offer) - risk_cost - contingency_cost

    def _speed_utility(self, offer: Offer) -> float:
        close_miss = (offer.close_days - self.target_close_days) / 30.0
        date_penalty = self.urgency * close_miss**2
        certainty_bonus = 0.010 * offer.close_probability
        return self._price_ratio(offer) - date_penalty + certainty_bonus

    def _certainty_utility(self, offer: Offer) -> float:
        execution_quality = offer.close_probability**self.certainty_beta
        contingency_multiplier = 0.96 + 0.04 * offer.contingency_strength
        return self._price_ratio(offer) * execution_quality * contingency_multiplier

    def _emotional_utility(self, offer: Offer) -> float:
        modeled_emotional_value = self.emotional_weight * offer.letter_quality
        unmodeled_fit = self.idiosyncratic_weight * offer.latent_emotional_fit
        close_bonus = 0.004 * offer.close_probability
        return self._price_ratio(offer) + modeled_emotional_value + unmodeled_fit + close_bonus

    def _distressed_utility(self, offer: Offer) -> float:
        if offer.price < self.price_floor:
            return -np.inf

        close_delay = max(0.0, (offer.close_days - self.target_close_days) / 30.0)
        urgency_penalty = self.urgency * close_delay
        close_certainty_bonus = 0.030 * offer.close_probability
        floor_clearance = 0.015 * ((offer.price - self.price_floor) / self.list_price)
        return self._price_ratio(offer) + close_certainty_bonus + floor_clearance - urgency_penalty


def sample_archetype(
    rng: np.random.Generator,
    prior: dict[SellerArchetype, float] | None = None,
) -> SellerArchetype:
    """Sample a seller archetype from a normalized or unnormalized prior."""

    prior = prior or DEFAULT_ARCHETYPE_PRIOR
    archetypes = list(prior.keys())
    weights = np.array([prior[a] for a in archetypes], dtype=float)
    if np.any(weights < 0) or not isfinite(float(weights.sum())) or weights.sum() <= 0:
        raise ValueError("archetype prior must have positive finite mass")
    probabilities = weights / weights.sum()
    selected_index = int(rng.choice(len(archetypes), p=probabilities))
    return archetypes[selected_index]


def make_seller(
    archetype: SellerArchetype,
    list_price: float,
    market_value: float,
    rng: np.random.Generator,
) -> Seller:
    """Create a calibrated seller instance for a generated house."""

    floor_multipliers = {
        SellerArchetype.PRICE_MAX: (0.970, 0.020),
        SellerArchetype.SPEED: (0.935, 0.025),
        SellerArchetype.CERTAINTY: (0.955, 0.020),
        SellerArchetype.EMOTIONAL: (0.940, 0.030),
        SellerArchetype.DISTRESSED: (0.875, 0.045),
    }
    floor_mean, floor_sd = floor_multipliers[archetype]
    floor_multiplier = float(np.clip(rng.normal(floor_mean, floor_sd), 0.75, 1.03))
    price_floor = min(list_price * floor_multiplier, market_value * 1.02)

    target_close = {
        SellerArchetype.PRICE_MAX: int(rng.integers(30, 46)),
        SellerArchetype.SPEED: int(rng.integers(14, 25)),
        SellerArchetype.CERTAINTY: int(rng.integers(25, 38)),
        SellerArchetype.EMOTIONAL: int(rng.integers(28, 43)),
        SellerArchetype.DISTRESSED: int(rng.integers(10, 22)),
    }[archetype]

    return Seller(
        archetype=archetype,
        list_price=list_price,
        market_value=market_value,
        price_floor=price_floor,
        target_close_days=target_close,
        risk_penalty=float(rng.uniform(0.012, 0.026)),
        urgency=float(
            {
                SellerArchetype.PRICE_MAX: rng.uniform(0.008, 0.018),
                SellerArchetype.SPEED: rng.uniform(0.055, 0.095),
                SellerArchetype.CERTAINTY: rng.uniform(0.015, 0.030),
                SellerArchetype.EMOTIONAL: rng.uniform(0.012, 0.026),
                SellerArchetype.DISTRESSED: rng.uniform(0.060, 0.110),
            }[archetype]
        ),
        certainty_beta=float(rng.uniform(1.8, 3.0)),
        emotional_weight=float(rng.uniform(0.045, 0.085)),
        idiosyncratic_weight=float(rng.uniform(0.020, 0.050)),
        contingency_penalty=float(rng.uniform(0.006, 0.018)),
    )


def _validate_unit_interval(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
