import numpy as np

from sim.auction import DEFAULT_SELECTION_TAU, FirstPriceSealedBidAuction, softmax_probabilities
from sim.sellers import Offer, Seller, SellerArchetype


def _seller(archetype: SellerArchetype = SellerArchetype.PRICE_MAX) -> Seller:
    return Seller(
        archetype=archetype,
        list_price=1_000_000,
        market_value=1_030_000,
        price_floor=900_000,
        target_close_days=30,
    )


def test_default_tau_calibrates_top_offer_to_sixty_to_seventy_percent() -> None:
    utilities = np.array([1.00, 1.01, 1.02, 1.03, 1.04])
    probabilities = softmax_probabilities(utilities, tau=DEFAULT_SELECTION_TAU)

    assert 0.60 <= probabilities[-1] <= 0.70
    assert np.isclose(probabilities.sum(), 1.0)


def test_auction_selection_is_stochastic_not_deterministic() -> None:
    seller = _seller()
    offers = [
        Offer(buyer_id="a", price=1_000_000),
        Offer(buyer_id="b", price=1_010_000),
        Offer(buyer_id="c", price=1_020_000),
        Offer(buyer_id="d", price=1_030_000),
        Offer(buyer_id="e", price=1_040_000),
    ]
    auction = FirstPriceSealedBidAuction()
    rng = np.random.default_rng(2026)

    winning_indices = [auction.run(seller, offers, rng).winning_index for _ in range(5_000)]
    top_win_rate = np.mean(np.array(winning_indices) == 4)

    assert 0.58 <= top_win_rate <= 0.72
    assert set(winning_indices) != {4}


def test_auction_returns_no_winner_when_all_offers_violate_floor() -> None:
    seller = _seller(SellerArchetype.DISTRESSED)
    seller = Seller(
        archetype=SellerArchetype.DISTRESSED,
        list_price=seller.list_price,
        market_value=seller.market_value,
        price_floor=950_000,
        target_close_days=seller.target_close_days,
    )
    offers = [
        Offer(buyer_id="a", price=900_000),
        Offer(buyer_id="b", price=949_999),
    ]

    result = FirstPriceSealedBidAuction().run(seller, offers, np.random.default_rng(1))

    assert result.winner is None
    assert result.winning_index is None
    assert np.all(result.probabilities == 0)

