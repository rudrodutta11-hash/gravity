"""Tests for contextual expected-attention baselines."""

import numpy as np
import pandas as pd

from src.expected_attention import (
    EXPECTED_FEATURE_COLUMNS,
    LearnedExpectedGravityModel,
    rule_based_expected_gravity,
)


def _context_frame(attacker_x: float, penalty: bool, nearby: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "attacker_x": [attacker_x],
            "attacker_y": [34.0],
            "distance_to_goal_m": [105.0 - attacker_x],
            "distance_to_touchline_m": [34.0],
            "centrality": [1.0],
            "on_ball": [True],
            "attacker_ball_distance_m": [0.5],
            "ball_x": [attacker_x],
            "ball_y": [34.0],
            "defenders_within_8m": [nearby],
            "attacking_third": [attacker_x >= 70.0],
            "penalty_area": [penalty],
            "transition_proxy": [0.0],
            "attacker_speed_mps": [0.0],
            "team_possession_proxy": [1.0],
            "defensive_block_speed_mps": [0.0],
        }
    )


def test_penalty_area_crowding_has_higher_expected_gravity() -> None:
    midfield = rule_based_expected_gravity(_context_frame(55.0, False, 1))
    penalty = rule_based_expected_gravity(_context_frame(94.0, True, 3))
    assert penalty.loc[0, "expected_gravity"] > midfield.loc[0, "expected_gravity"]


def test_learned_ridge_baseline_uses_context_not_identity() -> None:
    rng = np.random.default_rng(42)
    rows = 100
    training = pd.DataFrame(
        {
            column: rng.normal(size=rows)
            for column in EXPECTED_FEATURE_COLUMNS
        }
    )
    for column in (
        "on_ball",
        "attacking_third",
        "penalty_area",
        "ball_in_attacking_position",
        "attacking_transition",
    ):
        training[column] = rng.integers(0, 2, rows)
    training["player_id"] = np.where(np.arange(rows) % 3 == 0, "target", "comparison")
    training["raw_gravity"] = np.maximum(
        0.2
        + 0.3 * training["on_ball"]
        + 0.1 * training["defenders_within_8m"],
        0.0,
    )
    model = LearnedExpectedGravityModel("ridge").fit(training, target_player="target")
    prediction = model.predict(training.iloc[:5])
    assert prediction.shape == (5,)
    assert np.all(prediction >= 0)
    assert "player_id" not in model.feature_columns
