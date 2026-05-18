"""First-price sealed-bid auction with stochastic seller selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import softmax

from sim.sellers import Offer, Seller


DEFAULT_SELECTION_TAU = 0.010


@dataclass(frozen=True)
class AuctionResult:
    """Outcome of one seller selecting among sealed bids."""

    seller: Seller
    offers: tuple[Offer, ...]
    utilities: np.ndarray
    probabilities: np.ndarray
    winner: Offer | None
    winning_index: int | None

    @property
    def winning_price(self) -> float | None:
        return None if self.winner is None else self.winner.price


class FirstPriceSealedBidAuction:
    """Seller chooses an offer with softmax probability over latent utility."""

    def __init__(self, tau: float = DEFAULT_SELECTION_TAU) -> None:
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.tau = tau

    def evaluate(self, seller: Seller, offers: Sequence[Offer]) -> AuctionResult:
        """Compute utilities and selection probabilities without drawing a winner."""

        if not offers:
            raise ValueError("auction requires at least one offer")

        offer_tuple = tuple(offers)
        utilities = np.array([seller.utility(offer) for offer in offer_tuple], dtype=float)
        probabilities = softmax_probabilities(utilities, tau=self.tau)
        return AuctionResult(
            seller=seller,
            offers=offer_tuple,
            utilities=utilities,
            probabilities=probabilities,
            winner=None,
            winning_index=None,
        )

    def run(
        self,
        seller: Seller,
        offers: Sequence[Offer],
        rng: np.random.Generator,
    ) -> AuctionResult:
        """Draw a stochastic winner using seller utility softmax probabilities."""

        evaluated = self.evaluate(seller, offers)
        finite_mask = np.isfinite(evaluated.utilities)
        if not finite_mask.any():
            return evaluated

        winning_index = int(rng.choice(len(evaluated.offers), p=evaluated.probabilities))
        return AuctionResult(
            seller=seller,
            offers=evaluated.offers,
            utilities=evaluated.utilities,
            probabilities=evaluated.probabilities,
            winner=evaluated.offers[winning_index],
            winning_index=winning_index,
        )


def softmax_probabilities(utilities: np.ndarray, tau: float = DEFAULT_SELECTION_TAU) -> np.ndarray:
    """Convert utilities to choice probabilities, respecting -inf rejections."""

    if tau <= 0:
        raise ValueError("tau must be positive")

    utilities = np.asarray(utilities, dtype=float)
    probabilities = np.zeros_like(utilities, dtype=float)
    finite_mask = np.isfinite(utilities)
    if not finite_mask.any():
        return probabilities

    probabilities[finite_mask] = softmax(utilities[finite_mask] / tau)
    return probabilities


def run_auction(
    seller: Seller,
    offers: Sequence[Offer],
    rng: np.random.Generator,
    tau: float = DEFAULT_SELECTION_TAU,
) -> AuctionResult:
    """Convenience wrapper for a single first-price sealed-bid auction."""

    return FirstPriceSealedBidAuction(tau=tau).run(seller=seller, offers=offers, rng=rng)

