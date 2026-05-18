import numpy as np
import pandas as pd

from sim.buyers import BuyerPopulationConfig, generate_buyers
from sim.market import MarketConfig, generate_market
from sim.run import (
    BUYER_OFFER_PREFIX,
    SimulationConfig,
    generate_competitor_offers,
    run_paired_simulation,
    summarize_metrics,
)
from sim.strategies import default_strategies


def test_competitor_offer_generation_matches_house_count_and_offer_bounds() -> None:
    house = generate_market(MarketConfig(n_houses=20), seed=5)[0]
    offers = generate_competitor_offers(house, np.random.default_rng(1))

    assert len(offers) == house.n_competitors
    assert all(offer.price > 0 for offer in offers)
    assert all(not offer.buyer_id.startswith(BUYER_OFFER_PREFIX) for offer in offers)
    assert all(0 <= offer.latent_emotional_fit <= 1 for offer in offers)


def test_paired_simulation_is_reproducible() -> None:
    config = SimulationConfig(n_buyers=8, n_houses=40, seed=101)

    first_metrics, first_events = run_paired_simulation(config)
    second_metrics, second_events = run_paired_simulation(config)

    pd.testing.assert_frame_equal(first_metrics, second_metrics)
    pd.testing.assert_frame_equal(first_events, second_events)


def test_paired_simulation_outputs_one_metric_row_per_buyer_strategy() -> None:
    n_buyers = 6
    strategies = default_strategies()
    metrics, events = run_paired_simulation(
        SimulationConfig(n_buyers=n_buyers, n_houses=35, seed=202)
    )

    assert metrics.shape[0] == n_buyers * len(strategies)
    assert set(metrics["strategy"]) == {strategy.name.value for strategy in strategies}
    assert not events.empty


def test_shared_value_estimates_are_paired_across_strategies_when_all_houses_processed() -> None:
    metrics, events = run_paired_simulation(
        SimulationConfig(
            n_buyers=4,
            n_houses=25,
            seed=303,
            stop_on_first_win=False,
            loss_emotional_cost=0.0,
        )
    )
    assert not metrics.empty

    value_frame = events.dropna(subset=["estimated_private_value"])
    grouped = value_frame.groupby(["buyer_id", "house_id"])["estimated_private_value"].nunique()

    assert grouped.max() == 1


def test_metric_ranges_are_valid() -> None:
    metrics, _events = run_paired_simulation(SimulationConfig(n_buyers=10, n_houses=50, seed=404))

    assert (metrics["time_to_first_win"] >= 0).all()
    assert (metrics["time_to_first_win"] <= 90).all()
    assert (metrics["offers_made"] >= metrics["wins"]).all()
    assert (metrics["win_rate_per_offer"] >= 0).all()
    assert (metrics["win_rate_per_offer"] <= 1).all()
    assert (metrics["emotional_capital_remaining"] >= 0).all()


def test_summarize_metrics_returns_expected_strategy_rows() -> None:
    metrics, _events = run_paired_simulation(SimulationConfig(n_buyers=8, n_houses=45, seed=505))
    summary = summarize_metrics(metrics)

    assert summary.shape[0] == 4
    assert set(summary["strategy"]) == set(metrics["strategy"])
    assert (summary["n_buyers"] == 8).all()


def test_run_layer_uses_same_buyer_population_across_strategies() -> None:
    metrics, _events = run_paired_simulation(SimulationConfig(n_buyers=7, n_houses=35, seed=606))

    buyer_sets = metrics.groupby("strategy")["buyer_id"].apply(set)
    first_set = buyer_sets.iloc[0]

    assert all(buyer_set == first_set for buyer_set in buyer_sets)


def test_generated_buyers_and_market_are_not_mutated_by_run() -> None:
    market_config = MarketConfig(n_houses=10)
    buyer_config = BuyerPopulationConfig(n_buyers=3)
    before_houses = generate_market(market_config, seed=707)
    before_buyers = generate_buyers(buyer_config, seed=808)

    run_paired_simulation(
        SimulationConfig(
            n_buyers=3,
            n_houses=10,
            seed=707,
            market_config=market_config,
            buyer_config=buyer_config,
        )
    )

    after_houses = generate_market(market_config, seed=707)
    after_buyers = generate_buyers(buyer_config, seed=808)

    assert before_houses == after_houses
    assert before_buyers == after_buyers
