import numpy as np
import pandas as pd

from sim.analysis import (
    seller_choice_probability_frame,
    seller_parameter_sweep_frame,
    write_seller_effect_outputs,
)


def test_seller_choice_frame_has_expected_archetype_winners() -> None:
    frame = seller_choice_probability_frame()

    winners = (
        frame.sort_values("probability")
        .groupby("archetype", sort=False)
        .tail(1)
        .set_index("archetype")["offer"]
        .to_dict()
    )

    assert winners["price_max"] == "high_price"
    assert winners["speed"] == "fast"
    assert winners["certainty"] == "safe"
    assert winners["emotional"] == "personal"
    assert winners["distressed"] == "fast"


def test_seller_choice_frame_probabilities_sum_by_archetype() -> None:
    frame = seller_choice_probability_frame()
    probability_sums = frame.groupby("archetype")["probability"].sum()

    assert np.allclose(probability_sums.to_numpy(), 1.0)

    distressed_low_offer = frame[
        (frame["archetype"] == "distressed") & (frame["offer"] == "low_cash_fast")
    ].iloc[0]
    assert distressed_low_offer["utility"] == -np.inf
    assert distressed_low_offer["probability"] == 0.0


def test_parameter_sweep_frame_contains_all_sweeps_and_valid_probabilities() -> None:
    frame = seller_parameter_sweep_frame(points=5)

    assert set(frame["sweep"]) == {
        "price_max_risk_penalty",
        "speed_urgency",
        "certainty_beta",
        "emotional_weight",
        "distressed_price_floor",
    }

    grouped = frame.groupby(["sweep", "parameter_value"])["probability"].sum()
    assert np.all((np.isclose(grouped.to_numpy(), 1.0)) | (np.isclose(grouped.to_numpy(), 0.0)))
    assert np.isclose(grouped.min(), 0.0)

    above_floor = frame[
        (frame["sweep"] == "distressed_price_floor")
        & (frame["offer"] == "low_cash_fast")
        & (frame["parameter_value"] > 930_000)
    ]
    assert (above_floor["probability"] == 0.0).all()


def test_write_seller_effect_outputs_creates_csvs_and_pngs(tmp_path) -> None:
    outputs = write_seller_effect_outputs(tmp_path, points=7)

    for path in outputs.values():
        assert path.exists()
        assert path.stat().st_size > 0

    choice_frame = pd.read_csv(outputs["choice_csv"])
    sweep_frame = pd.read_csv(outputs["sweep_csv"])

    assert {"archetype", "offer", "utility", "probability"}.issubset(choice_frame.columns)
    assert {"sweep", "parameter", "parameter_value", "probability"}.issubset(
        sweep_frame.columns
    )
