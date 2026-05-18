"""Synthetic residential listing market generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.sellers import DEFAULT_ARCHETYPE_PRIOR, Seller, SellerArchetype, make_seller, sample_archetype


@dataclass(frozen=True)
class MarketConfig:
    """Calibration knobs for the synthetic housing market."""

    n_houses: int = 500
    days: int = 90
    median_home_value: float = 750_000.0
    home_value_sigma: float = 0.30
    median_sale_to_list_ratio: float = 1.03
    sale_to_list_sigma: float = 0.035
    p_multiple_offers: float = 0.45
    mean_competitors_given_multiple: float = 4.2
    archetype_prior: dict[SellerArchetype, float] | None = None

    def __post_init__(self) -> None:
        if self.n_houses <= 0:
            raise ValueError("n_houses must be positive")
        if self.days <= 0:
            raise ValueError("days must be positive")
        if self.median_home_value <= 0:
            raise ValueError("median_home_value must be positive")
        if self.home_value_sigma <= 0:
            raise ValueError("home_value_sigma must be positive")
        if self.median_sale_to_list_ratio <= 0:
            raise ValueError("median_sale_to_list_ratio must be positive")
        if self.sale_to_list_sigma < 0:
            raise ValueError("sale_to_list_sigma cannot be negative")
        if not 0 <= self.p_multiple_offers <= 1:
            raise ValueError("p_multiple_offers must be in [0, 1]")
        if self.mean_competitors_given_multiple < 1:
            raise ValueError("mean_competitors_given_multiple must be at least 1")


@dataclass(frozen=True)
class HouseFeatures:
    """Observable house features used by buyer valuation functions."""

    bedrooms: int
    commute_minutes: float
    school_score: float
    condition_score: float
    lot_size_sqft: float

    def __post_init__(self) -> None:
        if self.bedrooms <= 0:
            raise ValueError("bedrooms must be positive")
        if self.commute_minutes <= 0:
            raise ValueError("commute_minutes must be positive")
        if not 1 <= self.school_score <= 10:
            raise ValueError("school_score must be in [1, 10]")
        if not 0 <= self.condition_score <= 1:
            raise ValueError("condition_score must be in [0, 1]")
        if self.lot_size_sqft <= 0:
            raise ValueError("lot_size_sqft must be positive")

    def normalized_vector(self) -> np.ndarray:
        """Return comparable feature scores where higher is better."""

        return np.array(
            [
                np.clip((self.bedrooms - 3.0) / 2.0, -1.0, 1.0),
                np.clip((35.0 - self.commute_minutes) / 30.0, -1.0, 1.0),
                np.clip((self.school_score - 5.5) / 4.5, -1.0, 1.0),
                np.clip((self.condition_score - 0.5) / 0.5, -1.0, 1.0),
                np.clip((np.log(self.lot_size_sqft) - np.log(5_000.0)) / 0.75, -1.0, 1.0),
            ],
            dtype=float,
        )


@dataclass(frozen=True)
class House:
    """A listed house and the latent seller attached to it."""

    house_id: int
    arrival_day: float
    market_value: float
    list_price: float
    seller: Seller
    n_competitors: int
    features: HouseFeatures

    @property
    def value_to_list_ratio(self) -> float:
        return self.market_value / self.list_price

    @property
    def has_multiple_offers(self) -> bool:
        return self.n_competitors > 0


def generate_market(
    config: MarketConfig | None = None,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> list[House]:
    """Generate houses over the simulation window.

    Given a fixed number of houses, sorted uniform arrival times are the
    conditional distribution of a homogeneous Poisson process.
    """

    config = config or MarketConfig()
    if rng is None:
        rng = np.random.default_rng(seed)
    elif seed is not None:
        raise ValueError("provide either seed or rng, not both")

    arrival_days = np.sort(rng.uniform(0.0, float(config.days), size=config.n_houses))
    market_values = rng.lognormal(
        mean=np.log(config.median_home_value),
        sigma=config.home_value_sigma,
        size=config.n_houses,
    )
    value_to_list_ratios = rng.lognormal(
        mean=np.log(config.median_sale_to_list_ratio),
        sigma=config.sale_to_list_sigma,
        size=config.n_houses,
    )
    list_prices = market_values / value_to_list_ratios
    prior = config.archetype_prior or DEFAULT_ARCHETYPE_PRIOR

    houses: list[House] = []
    for house_id, arrival_day in enumerate(arrival_days):
        archetype = sample_archetype(rng, prior=prior)
        seller = make_seller(
            archetype=archetype,
            list_price=float(list_prices[house_id]),
            market_value=float(market_values[house_id]),
            rng=rng,
        )
        houses.append(
            House(
                house_id=house_id,
                arrival_day=float(arrival_day),
                market_value=float(market_values[house_id]),
                list_price=float(list_prices[house_id]),
                seller=seller,
                n_competitors=_sample_competitors(config, rng),
                features=_sample_features(
                    market_value=float(market_values[house_id]),
                    median_home_value=config.median_home_value,
                    rng=rng,
                ),
            )
        )

    return houses


def market_calibration_summary(houses: list[House]) -> dict[str, float]:
    """Summarize realized calibration values for a generated market."""

    if not houses:
        raise ValueError("houses cannot be empty")

    competitor_counts = np.array([house.n_competitors for house in houses], dtype=float)
    value_to_list = np.array([house.value_to_list_ratio for house in houses], dtype=float)
    multiple_mask = competitor_counts > 0
    mean_competitors_multiple = (
        float(competitor_counts[multiple_mask].mean()) if multiple_mask.any() else 0.0
    )
    return {
        "n_houses": float(len(houses)),
        "median_value_to_list_ratio": float(np.median(value_to_list)),
        "p_multiple_offers": float(multiple_mask.mean()),
        "mean_competitors_given_multiple": mean_competitors_multiple,
        "mean_arrivals_per_day": float(len(houses) / max(house.arrival_day for house in houses)),
    }


def _sample_competitors(config: MarketConfig, rng: np.random.Generator) -> int:
    if rng.random() > config.p_multiple_offers:
        return 0

    poisson_mean = config.mean_competitors_given_multiple - 1.0
    return int(1 + rng.poisson(poisson_mean))


def _sample_features(
    *,
    market_value: float,
    median_home_value: float,
    rng: np.random.Generator,
) -> HouseFeatures:
    value_scale = np.log(market_value / median_home_value)
    bedrooms_mean = np.clip(2.7 + 0.8 * value_scale, 1.2, 5.2)
    bedrooms = int(np.clip(1 + rng.poisson(bedrooms_mean), 1, 7))
    commute_minutes = float(np.clip(rng.normal(35.0 - 4.0 * value_scale, 11.0), 5.0, 90.0))
    school_score = float(np.clip(rng.normal(5.8 + 1.1 * value_scale, 1.7), 1.0, 10.0))
    condition_score = float(np.clip(rng.beta(4.0, 2.2) + 0.04 * value_scale, 0.0, 1.0))
    lot_size_sqft = float(
        np.clip(
            rng.lognormal(mean=np.log(5_000.0) + 0.35 * value_scale, sigma=0.45),
            1_000.0,
            40_000.0,
        )
    )

    return HouseFeatures(
        bedrooms=bedrooms,
        commute_minutes=commute_minutes,
        school_score=school_score,
        condition_score=condition_score,
        lot_size_sqft=lot_size_sqft,
    )
