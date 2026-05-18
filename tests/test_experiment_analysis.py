import numpy as np
import pandas as pd

from run_experiment import run_sensitivity_sweeps, write_results_md
from sim.analysis import (
    bootstrap_mean_ci,
    calibrated_experiment_config,
    paired_metric_differences,
    strategy_metric_summary_with_ci,
)
from sim.strategies import StrategyConfig, ablation_strategies


def test_bootstrap_mean_ci_is_reproducible_and_contains_mean() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])

    first = bootstrap_mean_ci(values, iterations=200, seed=123)
    second = bootstrap_mean_ci(values, iterations=200, seed=123)

    assert first == second
    assert first[0] == values.mean()
    assert first[1] <= first[0] <= first[2]


def test_strategy_metric_summary_with_ci_returns_rows_per_metric_strategy() -> None:
    frame = pd.DataFrame(
        {
            "buyer_id": [1, 2, 1, 2],
            "strategy": ["naive", "naive", "full_system", "full_system"],
            "cumulative_surplus": [10.0, 20.0, 20.0, 40.0],
            "did_win": [True, False, True, True],
        }
    )

    summary = strategy_metric_summary_with_ci(
        frame,
        metrics=["cumulative_surplus", "did_win"],
        iterations=50,
        seed=10,
    )

    assert set(summary["strategy"]) == {"naive", "full_system"}
    assert set(summary["metric"]) == {"cumulative_surplus", "did_win"}
    assert (summary["n"] == 2).all()


def test_paired_metric_differences_uses_buyer_pairing() -> None:
    frame = pd.DataFrame(
        {
            "buyer_id": [1, 2, 1, 2],
            "strategy": ["naive", "naive", "full_system", "full_system"],
            "cumulative_surplus": [10.0, 20.0, 20.0, 40.0],
        }
    )

    differences = paired_metric_differences(
        frame,
        focal_strategy="full_system",
        baseline_strategies=["naive"],
        iterations=50,
        seed=11,
    )

    assert differences.shape[0] == 1
    assert differences.iloc[0]["mean_difference"] == 15.0
    assert differences.iloc[0]["percent_improvement"] == 1.0


def test_calibrated_experiment_config_is_harder_than_initial_defaults() -> None:
    config = calibrated_experiment_config(seed=1, n_buyers=12, n_houses=34)

    assert config.n_buyers == 12
    assert config.n_houses == 34
    assert config.resolved_market_config().p_multiple_offers >= 0.55
    assert config.resolved_buyer_config().median_budget < config.resolved_market_config().median_home_value


def test_ablation_strategies_have_expected_names() -> None:
    names = [strategy.name.value for strategy in ablation_strategies(StrategyConfig())]

    assert names == [
        "full_system",
        "full_no_winnability",
        "full_no_bayes",
        "full_no_bid_opt",
        "full_degraded_signal",
    ]


def test_write_results_md_creates_interpretation_file(tmp_path) -> None:
    headline_summary = pd.DataFrame(
        {
            "strategy": ["naive", "full_system"],
            "metric": ["cumulative_surplus", "cumulative_surplus"],
            "mean": [100.0, 130.0],
            "ci_low": [90.0, 120.0],
            "ci_high": [110.0, 140.0],
            "n": [10, 10],
        }
    )
    headline_pairwise = pd.DataFrame(
        {
            "baseline_strategy": ["naive"],
            "percent_improvement": [0.30],
            "mean_difference": [30.0],
        }
    )
    ablation_pairwise = pd.DataFrame(
        {
            "baseline_strategy": ["full_degraded_signal"],
            "mean_difference": [10.0],
            "percent_improvement": [0.10],
        }
    )
    sensitivity = pd.DataFrame({"sweep": ["signal_quality"], "value": [0.85]})

    output = tmp_path / "results.md"
    write_results_md(
        output,
        headline_summary=headline_summary,
        headline_pairwise=headline_pairwise,
        ablation_pairwise=ablation_pairwise,
        sensitivity=sensitivity,
        n_buyers=10,
        n_houses=20,
        bootstrap_iterations=50,
    )

    text = output.read_text()
    assert "Material-support criterion met" in text
    assert "FULL_SYSTEM" in text


def test_sensitivity_sweeps_smoke_runs_with_tiny_config() -> None:
    config = calibrated_experiment_config(seed=222, n_buyers=2, n_houses=8)
    result = run_sensitivity_sweeps(
        base_config=config,
        strategy_config=StrategyConfig(bid_grid_size=5, full_system_grid_size=4),
        bootstrap_iterations=10,
    )

    assert {"multiple_offer_frequency", "signal_quality", "seller_selection_tau"}.issubset(
        set(result["sweep"])
    )
    assert not result.empty
