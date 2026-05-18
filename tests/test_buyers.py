import numpy as np

from sim.buyers import Buyer, BuyerPopulationConfig, BuyerPreferences, generate_buyers
from sim.market import House, HouseFeatures, generate_market
from sim.sellers import Seller, SellerArchetype


def _seller() -> Seller:
    return Seller(
        archetype=SellerArchetype.PRICE_MAX,
        list_price=1_000_000,
        market_value=1_030_000,
        price_floor=930_000,
    )


def _house(features: HouseFeatures, market_value: float = 1_000_000) -> House:
    return House(
        house_id=1,
        arrival_day=0.0,
        market_value=market_value,
        list_price=970_000,
        seller=_seller(),
        n_competitors=3,
        features=features,
    )


def test_market_generation_adds_valid_house_features() -> None:
    houses = generate_market(seed=11)

    assert all(house.features.bedrooms > 0 for house in houses)
    assert all(1 <= house.features.school_score <= 10 for house in houses)
    assert all(0 <= house.features.condition_score <= 1 for house in houses)


def test_buyer_latent_valuation_depends_on_preferences_and_features() -> None:
    school_buyer = Buyer(
        buyer_id=1,
        budget=1_200_000,
        preferences=BuyerPreferences(
            bedrooms=0.0,
            commute=0.0,
            school=1.0,
            condition=0.0,
            lot=0.0,
            intensity=0.20,
        ),
        time_pressure=0.01,
        emotional_capital=5.0,
        risk_preference=0.5,
    )
    commute_buyer = Buyer(
        buyer_id=2,
        budget=1_200_000,
        preferences=BuyerPreferences(
            bedrooms=0.0,
            commute=1.0,
            school=0.0,
            condition=0.0,
            lot=0.0,
            intensity=0.20,
        ),
        time_pressure=0.01,
        emotional_capital=5.0,
        risk_preference=0.5,
    )
    great_schools_long_commute = _house(
        HouseFeatures(
            bedrooms=3,
            commute_minutes=70,
            school_score=10,
            condition_score=0.6,
            lot_size_sqft=5_000,
        )
    )
    weak_schools_short_commute = _house(
        HouseFeatures(
            bedrooms=3,
            commute_minutes=10,
            school_score=2,
            condition_score=0.6,
            lot_size_sqft=5_000,
        )
    )

    assert school_buyer.latent_valuation(
        great_schools_long_commute
    ) > school_buyer.latent_valuation(weak_schools_short_commute)
    assert commute_buyer.latent_valuation(
        weak_schools_short_commute
    ) > commute_buyer.latent_valuation(great_schools_long_commute)


def test_buyer_noisy_value_estimate_improves_with_houses_seen() -> None:
    buyer = generate_buyers(BuyerPopulationConfig(n_buyers=1), seed=42)[0]
    house = generate_market(seed=99)[0]
    rng = np.random.default_rng(2026)

    early = np.array([buyer.estimate_valuation(house, rng, houses_seen=0) for _ in range(4_000)])
    late = np.array([buyer.estimate_valuation(house, rng, houses_seen=80) for _ in range(4_000)])
    latent = buyer.latent_valuation(house)

    assert late.std() < early.std() * 0.55
    assert abs(early.mean() - latent) / latent < 0.01
    assert abs(late.mean() - latent) / latent < 0.01


def test_generate_buyers_is_reproducible_with_seed() -> None:
    config = BuyerPopulationConfig(n_buyers=10)

    first = generate_buyers(config, seed=123)
    second = generate_buyers(config, seed=123)

    assert first == second


def test_generated_buyers_have_valid_ranges() -> None:
    buyers = generate_buyers(BuyerPopulationConfig(n_buyers=200), seed=17)

    assert all(buyer.budget > 0 for buyer in buyers)
    assert all(0 <= buyer.risk_preference <= 1 for buyer in buyers)
    assert all(buyer.emotional_capital >= 0 for buyer in buyers)
    assert all(buyer.time_pressure >= 0 for buyer in buyers)
