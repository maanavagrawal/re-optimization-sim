import numpy as np

from sim.sellers import Offer, Seller, SellerArchetype


def _seller(archetype: SellerArchetype, **overrides) -> Seller:
    params = {
        "archetype": archetype,
        "list_price": 1_000_000,
        "market_value": 1_030_000,
        "price_floor": 930_000,
        "target_close_days": 21,
        "risk_penalty": 0.020,
        "urgency": 0.080,
        "certainty_beta": 2.4,
        "emotional_weight": 0.070,
        "idiosyncratic_weight": 0.040,
        "contingency_penalty": 0.012,
    }
    params.update(overrides)
    return Seller(**params)


def test_price_max_is_quasi_linear_but_penalizes_execution_risk() -> None:
    seller = _seller(SellerArchetype.PRICE_MAX)
    strong_lower_offer = Offer(
        buyer_id="lower",
        price=1_020_000,
        close_probability=0.98,
        contingency_strength=1.0,
    )
    risky_higher_offer = Offer(
        buyer_id="higher",
        price=1_025_000,
        close_probability=0.10,
        contingency_strength=0.0,
    )

    assert seller.utility(strong_lower_offer) > seller.utility(risky_higher_offer)


def test_speed_seller_has_quadratic_close_date_penalty() -> None:
    seller = _seller(SellerArchetype.SPEED, target_close_days=14, urgency=0.10)
    on_time = Offer(buyer_id="on-time", price=1_000_000, close_days=14)
    very_late = Offer(buyer_id="late", price=1_040_000, close_days=60)

    assert seller.utility(on_time) > seller.utility(very_late)


def test_certainty_seller_uses_multiplicative_close_probability() -> None:
    seller = _seller(SellerArchetype.CERTAINTY, certainty_beta=2.8)
    certain_offer = Offer(
        buyer_id="certain",
        price=1_000_000,
        close_probability=0.99,
        contingency_strength=1.0,
    )
    uncertain_offer = Offer(
        buyer_id="uncertain",
        price=1_080_000,
        close_probability=0.65,
        contingency_strength=0.2,
    )

    assert seller.utility(certain_offer) > seller.utility(uncertain_offer)


def test_emotional_seller_uses_letter_and_unmodeled_fit() -> None:
    seller = _seller(SellerArchetype.EMOTIONAL)
    plain = Offer(buyer_id="plain", price=1_000_000, letter_quality=0.0)
    strong_letter = Offer(buyer_id="letter", price=1_000_000, letter_quality=1.0)
    idiosyncratic_fit = Offer(
        buyer_id="fit",
        price=990_000,
        letter_quality=0.0,
        latent_emotional_fit=1.0,
    )

    assert seller.utility(strong_letter) > seller.utility(plain)
    assert seller.utility(idiosyncratic_fit) > seller.utility(plain)


def test_distressed_seller_has_hard_floor() -> None:
    seller = _seller(SellerArchetype.DISTRESSED, price_floor=950_000)
    below_floor = Offer(buyer_id="below", price=949_999)
    at_floor = Offer(buyer_id="floor", price=950_000)

    assert seller.utility(below_floor) == -np.inf
    assert np.isfinite(seller.utility(at_floor))

