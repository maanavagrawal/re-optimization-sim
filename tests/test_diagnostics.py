import numpy as np

from sim.auction import FirstPriceSealedBidAuction
from sim.buyers import BuyerPopulationConfig, generate_buyers
from sim.diagnostics import (
    ContingencyCostRealization,
    compute_real_and_oracle_offer_pair,
    run_paired_real_and_oracle_auctions,
)
from sim.market import MarketConfig, generate_market
from sim.run import generate_competitor_offers
from sim.search import ListingView
from sim.sellers import SellerArchetype
from sim.signals import ListingAgentSignal
from sim.strategies import DecisionContext, FullSystemStrategy, StrategyConfig


class OneHotPosteriorFullSystemStrategy(FullSystemStrategy):
    def __init__(self, true_archetype: SellerArchetype) -> None:
        super().__init__(StrategyConfig(full_system_grid_size=5))
        self.true_archetype = true_archetype

    def posterior(self, context):
        return {
            archetype: 1.0 if archetype == self.true_archetype else 0.0
            for archetype in SellerArchetype
        }


def test_oracle_counterfactual_uses_identical_decision_rng_state_for_identical_inputs():
    house = generate_market(MarketConfig(n_houses=1), rng=np.random.default_rng(101))[0]
    buyer = generate_buyers(
        BuyerPopulationConfig(n_buyers=1),
        rng=np.random.default_rng(202),
    )[0]
    signal = ListingAgentSignal(
        house_id=house.house_id,
        observed_at_day=house.arrival_day,
        observed_archetype=house.seller.archetype,
        estimated_n_competitors=house.n_competitors,
        estimated_price_floor=house.seller.price_floor,
        skill=0.85,
    )
    context = DecisionContext(
        buyer=buyer,
        listing=ListingView.from_house(house),
        signal=signal,
        estimated_private_value=buyer.latent_valuation(house),
    )
    strategy = OneHotPosteriorFullSystemStrategy(house.seller.archetype)

    paired = compute_real_and_oracle_offer_pair(
        source_strategy=strategy,
        context=context,
        house=house,
        rng=np.random.default_rng(303),
    )

    assert paired.real_decision.offer == paired.oracle_counterfactual.offer
    assert (
        paired.real_decision.expected_surplus
        == paired.oracle_counterfactual.expected_surplus_oracle
    )


def test_oracle_counterfactual_uses_identical_auction_rng_state_for_identical_offers():
    house = generate_market(MarketConfig(n_houses=1), rng=np.random.default_rng(404))[0]
    buyer = generate_buyers(
        BuyerPopulationConfig(n_buyers=1),
        rng=np.random.default_rng(505),
    )[0]
    signal = ListingAgentSignal(
        house_id=house.house_id,
        observed_at_day=house.arrival_day,
        observed_archetype=house.seller.archetype,
        estimated_n_competitors=house.n_competitors,
        estimated_price_floor=house.seller.price_floor,
        skill=0.85,
    )
    context = DecisionContext(
        buyer=buyer,
        listing=ListingView.from_house(house),
        signal=signal,
        estimated_private_value=buyer.latent_valuation(house),
    )
    strategy = OneHotPosteriorFullSystemStrategy(house.seller.archetype)
    paired = compute_real_and_oracle_offer_pair(
        source_strategy=strategy,
        context=context,
        house=house,
        rng=np.random.default_rng(606),
    )
    competitor_offers = generate_competitor_offers(house, np.random.default_rng(707))

    auction_pair = run_paired_real_and_oracle_auctions(
        auction=FirstPriceSealedBidAuction(),
        house=house,
        real_offer=paired.real_decision.offer,
        oracle_offer=paired.oracle_counterfactual.offer,
        competitor_offers=competitor_offers,
        auction_rng=np.random.default_rng(808),
        v_true=buyer.latent_valuation(house),
        oracle_contingency_costs=ContingencyCostRealization(),
    )

    assert auction_pair.real_result.winning_index == auction_pair.oracle_result.winning_index
    assert auction_pair.real_result.winning_price == auction_pair.oracle_result.winning_price
