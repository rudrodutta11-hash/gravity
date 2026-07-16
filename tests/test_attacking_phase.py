"""Tests for possession-gated attacking and player-relevance eligibility."""

import numpy as np
import pandas as pd

from src.config import AttackingPhaseConfig
from src.gravity import add_attacking_phase_features


def _classify(rows: list[dict[str, object]]) -> pd.DataFrame:
    defaults: dict[str, object] = {
        "period": 1,
        "possession_team": "home",
        "team_possession_proxy": 1.0,
        "ball_y": 34.0,
        "ball_state": "detected",
        "ball_vx_mps": 0.0,
        "attacker_x": 60.0,
        "attacker_y": 34.0,
        "attacker_vx_mps": 0.0,
        "attacker_speed_mps": 0.0,
        "attacker_ball_distance_m": 5.0,
        "on_ball": False,
        "defenders_within_12m": 0,
        "closest_defender_distance_m": 30.0,
        "closing_defenders": 0,
    }
    materialized = []
    for index, row in enumerate(rows):
        materialized.append({**defaults, "time_s": float(index), **row})
    return add_attacking_phase_features(
        pd.DataFrame(materialized),
        "home",
        105.0,
        68.0,
        AttackingPhaseConfig(),
    )


def test_defending_and_harmless_goalkeeper_possession_are_not_applicable() -> None:
    result = _classify(
        [
            {
                "possession_team": "away",
                "ball_x": 85.0,
                "attacker_x": 80.0,
                "defenders_within_12m": 1,
            },
            {
                "possession_team": "home",
                "ball_x": 5.0,
                "attacker_x": 5.0,
                "on_ball": True,
                "attacker_ball_distance_m": 0.0,
            },
        ]
    )
    assert not result["is_gravity_eligible"].any()
    assert result.loc[0, "attacking_phase_exclusion_reason"] == "team_not_in_possession"
    assert result.loc[1, "attacking_phase_exclusion_reason"] == "ball_not_in_attack_or_forward_transition"


def test_counterattack_becomes_eligible_when_forward_transition_begins() -> None:
    result = _classify(
        [
            {"ball_x": 20.0, "attacker_x": 30.0, "attacker_ball_distance_m": 10.0},
            {
                "ball_x": 28.0,
                "ball_vx_mps": 2.0,
                "attacker_x": 35.0,
                "attacker_ball_distance_m": 7.0,
                "defenders_within_12m": 1,
            },
        ]
    )
    assert not result.loc[0, "is_gravity_eligible"]
    assert result.loc[1, "attacking_transition"]
    assert result.loc[1, "relevant_off_ball"]
    assert result.loc[1, "is_gravity_eligible"]


def test_far_side_winger_pinning_fullback_stays_eligible_far_from_ball() -> None:
    result = _classify(
        [
            {
                "ball_x": 82.0,
                "ball_y": 8.0,
                "attacker_x": 78.0,
                "attacker_y": 62.0,
                "attacker_ball_distance_m": 54.1,
                "defenders_within_12m": 1,
                "closest_defender_distance_m": 5.0,
            }
        ]
    )
    assert result.loc[0, "pins_defender_in_attacking_half"]
    assert result.loc[0, "relevant_off_ball"]
    assert result.loc[0, "is_gravity_eligible"]


def test_player_far_from_ball_and_attacking_structure_is_excluded() -> None:
    result = _classify(
        [
            {
                "ball_x": 85.0,
                "attacker_x": 20.0,
                "attacker_ball_distance_m": 65.0,
                "defenders_within_12m": 0,
            }
        ]
    )
    assert result.loc[0, "attacking_context_eligible"]
    assert not result.loc[0, "is_gravity_eligible"]
    assert result.loc[0, "gravity_state"] == "not_applicable"
    assert result.loc[0, "attacking_phase_exclusion_reason"] == "player_not_in_active_attacking_structure"


def test_neutral_provider_possession_is_not_replaced_by_coordinate_guess() -> None:
    result = _classify(
        [
            {"possession_team": "home", "ball_x": 75.0, "on_ball": True},
            {
                "possession_team": None,
                "team_possession_proxy": 1.0,
                "ball_x": 80.0,
                "on_ball": True,
            },
        ]
    )
    assert result.loc[1, "possession_label_source"] == "provider_neutral_or_uncertain"
    assert not result.loc[1, "possession_is_certain"]
    assert not result.loc[1, "is_gravity_eligible"]
    assert result.loc[1, "attacking_phase_exclusion_reason"] == "possession_neutral_or_uncertain"


def test_ball_out_of_play_is_not_applicable() -> None:
    result = _classify(
        [{"ball_x": 106.0, "attacker_x": 95.0, "on_ball": True}]
    )
    assert not result.loc[0, "ball_in_play"]
    assert not result.loc[0, "is_gravity_eligible"]
    assert np.isfinite(result.loc[0, "attacker_ball_distance_m"])
