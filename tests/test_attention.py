"""Tests for closing, reaction, proximity, and attention mathematics."""

import numpy as np

from src.attention import (
    closing_velocity,
    defender_attention_score,
    estimate_reaction,
    proximity_score,
)
from src.config import AttentionConfig


def test_defender_moving_directly_toward_attacker_is_positive() -> None:
    assert closing_velocity(10, 0, 0, 0, 2, 0) == 2.0


def test_defender_moving_perpendicular_is_zero() -> None:
    assert closing_velocity(10, 0, 0, 0, 0, 2) == 0.0


def test_defender_moving_away_is_negative() -> None:
    assert closing_velocity(10, 0, 0, 0, -2, 0) == -2.0


def test_proximity_score_decay() -> None:
    scores = proximity_score(np.array([0.0, 5.0, 10.0]), sigma_m=5.0)
    np.testing.assert_allclose(scores, [1.0, np.exp(-1), np.exp(-2)])
    assert scores[0] > scores[1] > scores[2]


def test_reaction_coefficient_is_bounded() -> None:
    result = estimate_reaction(
        closing_to_player_mps=[-100.0, 100.0, np.nan],
        distance_decrease_m=[-100.0, 100.0, np.nan],
        closing_to_ball_mps=[100.0, -100.0, np.nan],
        attacker_has_ball=[0, 1, 0],
    )
    assert result["reaction_coefficient"].between(0.0, 1.0).all()
    component_columns = [column for column in result if column.endswith("component")]
    assert all(result[column].dropna().between(0.0, 1.0).all() for column in component_columns)


def test_attention_score_clipping() -> None:
    result = defender_attention_score(
        proximity=1.0,
        closing_velocity_mps=100.0,
        reaction_coefficient=1.0,
        config=AttentionConfig(
            alpha=10.0,
            max_velocity_multiplier=1.5,
            max_attention_per_defender=0.8,
        ),
    )
    assert result.loc[0, "velocity_multiplier"] == 1.5
    assert result.loc[0, "attention"] == 0.8


def test_missing_coordinates_produce_missing_closing_and_attention() -> None:
    closing = closing_velocity(np.nan, 0, 0, 0, 1, 0)
    assert np.isnan(closing)
    result = defender_attention_score(0.5, closing, 0.5)
    assert np.isnan(result.loc[0, "attention"])


def test_coincident_positions_do_not_divide_by_zero() -> None:
    assert np.isnan(closing_velocity(0, 0, 0, 0, 1, 1))
