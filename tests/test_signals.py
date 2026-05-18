import dataclasses

import numpy as np

from sim.market import generate_market
from sim.signals import (
    SignalModelConfig,
    archetype_signal_diagonal,
    archetype_signal_probabilities,
    confusion_matrix_frame,
    estimate_competitors,
    estimate_price_floor,
    observe_listing_signal,
    posterior_from_signal,
    sample_observed_archetype,
)
from sim.sellers import DEFAULT_ARCHETYPE_PRIOR, SellerArchetype


def test_signal_diagonal_matches_skill_formula() -> None:
    assert np.isclose(archetype_signal_diagonal(0.0), 0.20)
    assert np.isclose(archetype_signal_diagonal(0.55), 0.20 + 0.70 * 0.55)
    assert np.isclose(archetype_signal_diagonal(1.0), 0.90)


def test_confusion_rows_sum_and_have_expected_diagonal() -> None:
    skill = 0.85
    matrix = confusion_matrix_frame(skill)
    row_sums = matrix.groupby("true_archetype")["probability"].sum()

    assert np.allclose(row_sums.to_numpy(), 1.0)

    diagonal = matrix[matrix["true_archetype"] == matrix["observed_archetype"]]
    assert np.allclose(diagonal["probability"].to_numpy(), archetype_signal_diagonal(skill))


def test_sampled_archetype_signal_is_noisy_but_calibrated() -> None:
    rng = np.random.default_rng(123)
    skill = 0.55
    true_archetype = SellerArchetype.CERTAINTY
    draws = [
        sample_observed_archetype(true_archetype, skill, rng)
        for _ in range(20_000)
    ]
    empirical_diagonal = np.mean([draw == true_archetype for draw in draws])

    assert any(draw != draws[0] for draw in draws)
    assert abs(empirical_diagonal - archetype_signal_diagonal(skill)) < 0.02


def test_signal_observation_does_not_expose_ground_truth_fields() -> None:
    house = generate_market(seed=5)[0]
    signal = observe_listing_signal(house, skill=0.85, rng=np.random.default_rng(1))
    signal_fields = {field.name for field in dataclasses.fields(signal)}

    assert "true_archetype" not in signal_fields
    assert "true_price_floor" not in signal_fields
    assert "true_n_competitors" not in signal_fields
    assert signal.house_id == house.house_id


def test_posterior_updates_toward_observed_archetype() -> None:
    house = generate_market(seed=9)[0]
    signal = observe_listing_signal(house, skill=0.85, rng=np.random.default_rng(2))
    signal = dataclasses.replace(signal, observed_archetype=SellerArchetype.DISTRESSED)

    posterior = posterior_from_signal(signal, DEFAULT_ARCHETYPE_PRIOR)

    assert np.isclose(sum(posterior.values()), 1.0)
    assert posterior[SellerArchetype.DISTRESSED] > DEFAULT_ARCHETYPE_PRIOR[SellerArchetype.DISTRESSED]
    assert max(posterior, key=posterior.get) == SellerArchetype.DISTRESSED


def test_competitor_and_floor_estimates_are_upward_biased() -> None:
    rng = np.random.default_rng(77)
    config = SignalModelConfig()
    competitor_estimates = [
        estimate_competitors(3, skill=0.55, rng=rng, config=config) for _ in range(5_000)
    ]
    floor_estimates = [
        estimate_price_floor(
            true_price_floor=950_000,
            list_price=1_000_000,
            skill=0.55,
            rng=rng,
            config=config,
        )
        for _ in range(5_000)
    ]

    assert np.mean(competitor_estimates) > 3.3
    assert np.mean(floor_estimates) > 960_000


def test_higher_skill_reduces_continuous_floor_noise() -> None:
    low_skill_rng = np.random.default_rng(1)
    high_skill_rng = np.random.default_rng(1)

    low_skill_estimates = [
        estimate_price_floor(
            true_price_floor=950_000,
            list_price=1_000_000,
            skill=0.20,
            rng=low_skill_rng,
        )
        for _ in range(3_000)
    ]
    high_skill_estimates = [
        estimate_price_floor(
            true_price_floor=950_000,
            list_price=1_000_000,
            skill=0.90,
            rng=high_skill_rng,
        )
        for _ in range(3_000)
    ]

    assert np.std(high_skill_estimates) < np.std(low_skill_estimates)
