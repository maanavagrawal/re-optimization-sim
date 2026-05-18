"""Noisy listing-agent signal model."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping

import numpy as np
import pandas as pd

from sim.market import House
from sim.sellers import DEFAULT_ARCHETYPE_PRIOR, SellerArchetype


ARCHETYPE_ORDER = tuple(SellerArchetype)


def default_off_diagonal_weights() -> dict[SellerArchetype, dict[SellerArchetype, float]]:
    """Plausible archetype confusions before skill calibration."""

    return {
        SellerArchetype.PRICE_MAX: {
            SellerArchetype.SPEED: 0.25,
            SellerArchetype.CERTAINTY: 0.40,
            SellerArchetype.EMOTIONAL: 0.20,
            SellerArchetype.DISTRESSED: 0.15,
        },
        SellerArchetype.SPEED: {
            SellerArchetype.PRICE_MAX: 0.25,
            SellerArchetype.CERTAINTY: 0.20,
            SellerArchetype.EMOTIONAL: 0.15,
            SellerArchetype.DISTRESSED: 0.40,
        },
        SellerArchetype.CERTAINTY: {
            SellerArchetype.PRICE_MAX: 0.45,
            SellerArchetype.SPEED: 0.20,
            SellerArchetype.EMOTIONAL: 0.10,
            SellerArchetype.DISTRESSED: 0.25,
        },
        SellerArchetype.EMOTIONAL: {
            SellerArchetype.PRICE_MAX: 0.35,
            SellerArchetype.SPEED: 0.20,
            SellerArchetype.CERTAINTY: 0.25,
            SellerArchetype.DISTRESSED: 0.20,
        },
        SellerArchetype.DISTRESSED: {
            SellerArchetype.PRICE_MAX: 0.20,
            SellerArchetype.SPEED: 0.45,
            SellerArchetype.CERTAINTY: 0.25,
            SellerArchetype.EMOTIONAL: 0.10,
        },
    }


@dataclass(frozen=True)
class SignalModelConfig:
    """Config for noisy listing-agent observations."""

    off_diagonal_weights: Mapping[SellerArchetype, Mapping[SellerArchetype, float]] = field(
        default_factory=default_off_diagonal_weights
    )
    competitor_upward_bias: float = 0.65
    competitor_noise_sd: float = 1.35
    floor_upward_bias_pct: float = 0.015
    floor_noise_pct: float = 0.035

    def __post_init__(self) -> None:
        if self.competitor_upward_bias < 0:
            raise ValueError("competitor_upward_bias cannot be negative")
        if self.competitor_noise_sd < 0:
            raise ValueError("competitor_noise_sd cannot be negative")
        if self.floor_upward_bias_pct < 0:
            raise ValueError("floor_upward_bias_pct cannot be negative")
        if self.floor_noise_pct < 0:
            raise ValueError("floor_noise_pct cannot be negative")
        _validate_off_diagonal_weights(self.off_diagonal_weights)


@dataclass(frozen=True)
class ListingAgentSignal:
    """Noisy observation available to a buyer agent before bidding."""

    house_id: int
    observed_at_day: float
    observed_archetype: SellerArchetype
    estimated_n_competitors: int
    estimated_price_floor: float
    skill: float

    def __post_init__(self) -> None:
        if self.observed_at_day < 0:
            raise ValueError("observed_at_day cannot be negative")
        if self.estimated_n_competitors < 0:
            raise ValueError("estimated_n_competitors cannot be negative")
        if self.estimated_price_floor <= 0:
            raise ValueError("estimated_price_floor must be positive")
        validate_skill(self.skill)


def observe_listing_signal(
    house: House,
    skill: float,
    rng: np.random.Generator,
    config: SignalModelConfig | None = None,
) -> ListingAgentSignal:
    """Sample the noisy signal a buyer agent receives for a listing."""

    validate_skill(skill)
    config = config or SignalModelConfig()
    observed_archetype = sample_observed_archetype(house.seller.archetype, skill, rng, config)
    return ListingAgentSignal(
        house_id=house.house_id,
        observed_at_day=house.arrival_day,
        observed_archetype=observed_archetype,
        estimated_n_competitors=estimate_competitors(house.n_competitors, skill, rng, config),
        estimated_price_floor=estimate_price_floor(
            true_price_floor=house.seller.price_floor,
            list_price=house.list_price,
            skill=skill,
            rng=rng,
            config=config,
        ),
        skill=skill,
    )


def sample_observed_archetype(
    true_archetype: SellerArchetype,
    skill: float,
    rng: np.random.Generator,
    config: SignalModelConfig | None = None,
) -> SellerArchetype:
    """Sample z from P(z | true archetype, skill)."""

    probabilities = archetype_signal_probabilities(true_archetype, skill, config)
    values = list(probabilities.keys())
    weights = np.array([probabilities[value] for value in values], dtype=float)
    selected_index = int(rng.choice(len(values), p=weights))
    return values[selected_index]


def archetype_signal_probabilities(
    true_archetype: SellerArchetype,
    skill: float,
    config: SignalModelConfig | None = None,
) -> dict[SellerArchetype, float]:
    """Return P(observed archetype | true archetype, skill)."""

    validate_skill(skill)
    config = config or SignalModelConfig()
    diagonal = archetype_signal_diagonal(skill)
    off_diagonal_mass = 1.0 - diagonal
    off_diagonal = config.off_diagonal_weights[true_archetype]
    off_total = float(sum(off_diagonal.values()))

    probabilities = {archetype: 0.0 for archetype in ARCHETYPE_ORDER}
    probabilities[true_archetype] = diagonal
    for archetype, weight in off_diagonal.items():
        probabilities[archetype] = off_diagonal_mass * float(weight) / off_total
    return probabilities


def posterior_from_signal(
    signal: ListingAgentSignal,
    prior: Mapping[SellerArchetype, float] | None = None,
    config: SignalModelConfig | None = None,
) -> dict[SellerArchetype, float]:
    """Compute P(true archetype | observed signal, prior)."""

    prior = prior or DEFAULT_ARCHETYPE_PRIOR
    prior_probabilities = _normalize_distribution(prior)
    config = config or SignalModelConfig()
    unnormalized = {}

    for true_archetype, prior_probability in prior_probabilities.items():
        likelihood = archetype_signal_probabilities(true_archetype, signal.skill, config)[
            signal.observed_archetype
        ]
        unnormalized[true_archetype] = prior_probability * likelihood

    return _normalize_distribution(unnormalized)


def confusion_matrix_frame(
    skill: float,
    config: SignalModelConfig | None = None,
) -> pd.DataFrame:
    """Return the archetype signal confusion matrix as a DataFrame."""

    config = config or SignalModelConfig()
    rows = []
    for true_archetype in ARCHETYPE_ORDER:
        probabilities = archetype_signal_probabilities(true_archetype, skill, config)
        for observed_archetype, probability in probabilities.items():
            rows.append(
                {
                    "skill": skill,
                    "true_archetype": true_archetype.value,
                    "observed_archetype": observed_archetype.value,
                    "probability": probability,
                }
            )
    return pd.DataFrame(rows)


def estimate_competitors(
    true_n_competitors: int,
    skill: float,
    rng: np.random.Generator,
    config: SignalModelConfig | None = None,
) -> int:
    """Return an integer, noisy, slightly upward-biased competitor estimate."""

    if true_n_competitors < 0:
        raise ValueError("true_n_competitors cannot be negative")
    validate_skill(skill)
    config = config or SignalModelConfig()
    noise_scale = _noise_scale(skill)
    estimate = true_n_competitors + config.competitor_upward_bias
    estimate += rng.normal(0.0, config.competitor_noise_sd * noise_scale)
    return int(max(0, np.rint(estimate)))


def estimate_price_floor(
    *,
    true_price_floor: float,
    list_price: float,
    skill: float,
    rng: np.random.Generator,
    config: SignalModelConfig | None = None,
) -> float:
    """Return a continuous, noisy, upward-biased price-floor estimate."""

    if true_price_floor <= 0:
        raise ValueError("true_price_floor must be positive")
    if list_price <= 0:
        raise ValueError("list_price must be positive")
    validate_skill(skill)
    config = config or SignalModelConfig()
    noise_scale = _noise_scale(skill)
    estimate = true_price_floor + config.floor_upward_bias_pct * list_price
    estimate += rng.normal(0.0, config.floor_noise_pct * list_price * noise_scale)
    return float(max(1.0, estimate))


def archetype_signal_diagonal(skill: float) -> float:
    """Return P(z = true archetype | skill)."""

    validate_skill(skill)
    return 0.20 + 0.70 * skill


def validate_skill(skill: float) -> None:
    if not 0 <= skill <= 1:
        raise ValueError("skill must be in [0, 1]")


def _noise_scale(skill: float) -> float:
    return 1.15 - 0.65 * skill


def _normalize_distribution(
    values: Mapping[SellerArchetype, float],
) -> dict[SellerArchetype, float]:
    total = float(sum(values.values()))
    if total <= 0 or not isfinite(total):
        raise ValueError("distribution must have positive finite mass")
    normalized = {}
    for archetype, value in values.items():
        if value < 0:
            raise ValueError("distribution cannot contain negative mass")
        normalized[SellerArchetype(archetype)] = float(value) / total
    return normalized


def _validate_off_diagonal_weights(
    weights: Mapping[SellerArchetype, Mapping[SellerArchetype, float]],
) -> None:
    for true_archetype in ARCHETYPE_ORDER:
        if true_archetype not in weights:
            raise ValueError(f"missing off-diagonal weights for {true_archetype.value}")
        row = weights[true_archetype]
        if true_archetype in row and row[true_archetype] != 0:
            raise ValueError("off-diagonal weights cannot include positive diagonal mass")
        row_total = float(sum(row.values()))
        if row_total <= 0 or not isfinite(row_total):
            raise ValueError("off-diagonal rows must have positive finite mass")
        for observed_archetype, value in row.items():
            SellerArchetype(observed_archetype)
            if value < 0:
                raise ValueError("off-diagonal weights cannot be negative")

