"""Buyer population and valuation primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.market import House, HouseFeatures


FEATURE_NAMES = ("bedrooms", "commute", "school", "condition", "lot")


@dataclass(frozen=True)
class BuyerPreferences:
    """Feature weights for a buyer's latent valuation function."""

    bedrooms: float
    commute: float
    school: float
    condition: float
    lot: float
    intensity: float = 0.14

    def __post_init__(self) -> None:
        if self.intensity < 0:
            raise ValueError("intensity cannot be negative")
        if sum(abs(weight) for weight in self.raw_weights()) <= 0:
            raise ValueError("at least one preference weight must be nonzero")

    def raw_weights(self) -> tuple[float, float, float, float, float]:
        return (self.bedrooms, self.commute, self.school, self.condition, self.lot)

    def normalized_weights(self) -> np.ndarray:
        weights = np.array(self.raw_weights(), dtype=float)
        return weights / np.sum(np.abs(weights))

    def score(self, features: HouseFeatures) -> float:
        return float(np.dot(self.normalized_weights(), features.normalized_vector()))


@dataclass(frozen=True)
class Buyer:
    """A buyer with a latent valuation and noisy preference-elicitation estimates."""

    buyer_id: int
    budget: float
    preferences: BuyerPreferences
    time_pressure: float
    emotional_capital: float
    risk_preference: float
    initial_valuation_noise: float = 0.10
    learned_noise_floor: float = 0.025
    learning_rate: float = 0.035

    def __post_init__(self) -> None:
        if self.budget <= 0:
            raise ValueError("budget must be positive")
        if self.time_pressure < 0:
            raise ValueError("time_pressure cannot be negative")
        if self.emotional_capital < 0:
            raise ValueError("emotional_capital cannot be negative")
        if not 0 <= self.risk_preference <= 1:
            raise ValueError("risk_preference must be in [0, 1]")
        if self.initial_valuation_noise < 0:
            raise ValueError("initial_valuation_noise cannot be negative")
        if self.learned_noise_floor < 0:
            raise ValueError("learned_noise_floor cannot be negative")
        if self.learning_rate < 0:
            raise ValueError("learning_rate cannot be negative")

    def latent_valuation(self, house: House) -> float:
        """Return the buyer's true private value for a house."""

        preference_multiplier = 1.0 + self.preferences.intensity * self.preferences.score(
            house.features
        )
        preference_multiplier = float(np.clip(preference_multiplier, 0.70, 1.35))
        return float(house.market_value * preference_multiplier)

    def valuation_noise_sd(self, houses_seen: int) -> float:
        """Return estimate noise after observing a number of houses."""

        if houses_seen < 0:
            raise ValueError("houses_seen cannot be negative")
        remaining_noise = self.initial_valuation_noise * np.exp(-self.learning_rate * houses_seen)
        return float(self.learned_noise_floor + remaining_noise)

    def estimate_valuation(
        self,
        house: House,
        rng: np.random.Generator,
        houses_seen: int = 0,
    ) -> float:
        """Return a noisy estimate of the buyer's own private value."""

        latent_value = self.latent_valuation(house)
        noise = rng.normal(0.0, self.valuation_noise_sd(houses_seen))
        return float(max(1.0, latent_value * (1.0 + noise)))


@dataclass(frozen=True)
class BuyerPopulationConfig:
    """Config for synthetic buyer generation."""

    n_buyers: int = 2_000
    median_budget: float = 850_000.0
    budget_sigma: float = 0.32
    preference_intensity: float = 0.14
    initial_valuation_noise: float = 0.10
    learned_noise_floor: float = 0.025

    def __post_init__(self) -> None:
        if self.n_buyers <= 0:
            raise ValueError("n_buyers must be positive")
        if self.median_budget <= 0:
            raise ValueError("median_budget must be positive")
        if self.budget_sigma < 0:
            raise ValueError("budget_sigma cannot be negative")
        if self.preference_intensity < 0:
            raise ValueError("preference_intensity cannot be negative")
        if self.initial_valuation_noise < 0:
            raise ValueError("initial_valuation_noise cannot be negative")
        if self.learned_noise_floor < 0:
            raise ValueError("learned_noise_floor cannot be negative")


def generate_buyers(
    config: BuyerPopulationConfig | None = None,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> list[Buyer]:
    """Generate a reproducible paired buyer population."""

    config = config or BuyerPopulationConfig()
    if rng is None:
        rng = np.random.default_rng(seed)
    elif seed is not None:
        raise ValueError("provide either seed or rng, not both")

    buyers = []
    budgets = rng.lognormal(
        mean=np.log(config.median_budget),
        sigma=config.budget_sigma,
        size=config.n_buyers,
    )

    for buyer_id, budget in enumerate(budgets):
        buyers.append(
            Buyer(
                buyer_id=buyer_id,
                budget=float(budget),
                preferences=_sample_preferences(rng, config.preference_intensity),
                time_pressure=float(np.clip(rng.gamma(shape=2.0, scale=0.010), 0.0, 0.08)),
                emotional_capital=float(rng.uniform(3.0, 9.0)),
                risk_preference=float(rng.beta(2.0, 2.0)),
                initial_valuation_noise=config.initial_valuation_noise,
                learned_noise_floor=config.learned_noise_floor,
            )
        )

    return buyers


def _sample_preferences(
    rng: np.random.Generator,
    intensity: float,
) -> BuyerPreferences:
    weights = rng.dirichlet(np.array([1.3, 1.2, 1.1, 1.2, 0.9]))
    return BuyerPreferences(
        bedrooms=float(weights[0]),
        commute=float(weights[1]),
        school=float(weights[2]),
        condition=float(weights[3]),
        lot=float(weights[4]),
        intensity=intensity,
    )
