"""Transparent Phase 1 defensive-attention functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import AttentionConfig, ReactionConfig


def closing_velocity(
    attacker_x: Any,
    attacker_y: Any,
    defender_x: Any,
    defender_y: Any,
    defender_vx: Any,
    defender_vy: Any,
    epsilon: float = 1e-9,
) -> float | np.ndarray:
    """Project defender velocity onto the direction to the attacker.

    Positive values mean movement toward the attacker, negative values mean
    movement away, and coincident/missing positions return NaN.
    """

    ax = np.asarray(attacker_x, dtype=float)
    ay = np.asarray(attacker_y, dtype=float)
    dx = np.asarray(defender_x, dtype=float)
    dy = np.asarray(defender_y, dtype=float)
    dvx = np.asarray(defender_vx, dtype=float)
    dvy = np.asarray(defender_vy, dtype=float)
    rx = ax - dx
    ry = ay - dy
    norm = np.hypot(rx, ry)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = dvx * rx / norm + dvy * ry / norm
    result = np.where(norm > epsilon, result, np.nan)
    return float(result) if np.asarray(result).ndim == 0 else result


def proximity_score(distance_m: Any, sigma_m: float = 5.0) -> float | np.ndarray:
    """Return ``exp(-distance / sigma)`` with validation and NaN propagation."""

    if sigma_m <= 0:
        raise ValueError("sigma_m must be positive")
    distance = np.asarray(distance_m, dtype=float)
    score = np.exp(-np.maximum(distance, 0.0) / sigma_m)
    score = np.where(np.isfinite(distance), score, np.nan)
    return float(score) if score.ndim == 0 else score


def estimate_reaction(
    closing_to_player_mps: Any,
    distance_decrease_m: Any,
    closing_to_ball_mps: Any,
    attacker_has_ball: Any,
    config: ReactionConfig | None = None,
    recent_ball_engagement: Any = 0.0,
    normalized_displacement: Any = 0.0,
    follow_after_release: Any = 0.0,
    zone_entry: Any = 0.0,
) -> pd.DataFrame:
    """Estimate player-directed reaction and expose every heuristic component.

    This is an auditable movement heuristic, not a causal estimate. When the
    ball comparison is unavailable its component is neutral (0.5).
    """

    config = config or ReactionConfig()
    closing = np.asarray(closing_to_player_mps, dtype=float)
    decrease = np.asarray(distance_decrease_m, dtype=float)
    ball_closing = np.asarray(closing_to_ball_mps, dtype=float)
    has_ball = np.asarray(attacker_has_ball, dtype=float)
    engagement = np.asarray(recent_ball_engagement, dtype=float)
    displacement = np.asarray(normalized_displacement, dtype=float)
    following = np.asarray(follow_after_release, dtype=float)
    entering = np.asarray(zone_entry, dtype=float)
    (
        closing,
        decrease,
        ball_closing,
        has_ball,
        engagement,
        displacement,
        following,
        entering,
    ) = np.broadcast_arrays(
        closing,
        decrease,
        ball_closing,
        has_ball,
        engagement,
        displacement,
        following,
        entering,
    )

    closing_component = np.clip(
        np.maximum(closing, 0.0) / config.closing_scale_mps, 0.0, 1.0
    )
    decrease_component = np.clip(
        np.maximum(decrease, 0.0) / config.distance_decrease_scale_m, 0.0, 1.0
    )
    comparison_component = np.clip(
        0.5 + (closing - ball_closing) / (2.0 * config.comparison_scale_mps),
        0.0,
        1.0,
    )
    comparison_component = np.where(
        np.isfinite(ball_closing), comparison_component, 0.5
    )
    possession_component = np.clip(np.nan_to_num(has_ball, nan=0.0), 0.0, 1.0)
    engagement_component = np.clip(
        np.nan_to_num(engagement, nan=0.0), 0.0, 1.0
    )
    displacement_component = np.clip(
        np.nan_to_num(displacement, nan=0.0), 0.0, 1.0
    )
    follow_component = np.clip(np.nan_to_num(following, nan=0.0), 0.0, 1.0)
    zone_entry_component = np.clip(np.nan_to_num(entering, nan=0.0), 0.0, 1.0)

    weights = np.asarray(
        [
            config.closing_weight,
            config.distance_decrease_weight,
            config.player_vs_ball_weight,
            config.ball_engagement_weight,
            config.displacement_weight,
            config.attacker_has_ball_weight,
            config.follow_after_release_weight,
            config.zone_entry_weight,
        ],
        dtype=float,
    )
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("reaction weights must be non-negative with positive sum")
    stacked = np.vstack(
        [
            np.nan_to_num(closing_component, nan=0.0).ravel(),
            np.nan_to_num(decrease_component, nan=0.0).ravel(),
            comparison_component.ravel(),
            engagement_component.ravel(),
            displacement_component.ravel(),
            possession_component.ravel(),
            follow_component.ravel(),
            zone_entry_component.ravel(),
        ]
    )
    coefficient = np.average(stacked, axis=0, weights=weights)

    return pd.DataFrame(
        {
            "reaction_closing_component": closing_component.ravel(),
            "reaction_distance_decrease_component": decrease_component.ravel(),
            "reaction_player_vs_ball_component": comparison_component.ravel(),
            "reaction_ball_engagement_component": engagement_component.ravel(),
            "reaction_displacement_component": displacement_component.ravel(),
            "reaction_attacker_has_ball_component": possession_component.ravel(),
            "reaction_follow_after_release_component": follow_component.ravel(),
            "reaction_zone_entry_component": zone_entry_component.ravel(),
            "reaction_coefficient": np.clip(coefficient, 0.0, 1.0),
        }
    )


def defender_attention_score(
    proximity: Any,
    closing_velocity_mps: Any,
    reaction_coefficient: Any,
    config: AttentionConfig | None = None,
    normalized_displacement: Any = 0.0,
) -> pd.DataFrame:
    """Calculate clipped velocity multiplier and individual attention score."""

    config = config or AttentionConfig()
    proximity_values = np.asarray(proximity, dtype=float)
    closing_values = np.asarray(closing_velocity_mps, dtype=float)
    reaction_values = np.asarray(reaction_coefficient, dtype=float)
    displacement_values = np.asarray(normalized_displacement, dtype=float)
    proximity_values, closing_values, reaction_values, displacement_values = np.broadcast_arrays(
        proximity_values, closing_values, reaction_values, displacement_values
    )
    clipped_closing = np.clip(
        np.maximum(closing_values, 0.0), 0.0, config.max_closing_velocity_mps
    )
    multiplier = np.clip(
        1.0 + config.alpha * clipped_closing,
        1.0,
        config.max_velocity_multiplier,
    )
    displacement_multiplier = np.clip(
        1.0 + config.beta * np.clip(displacement_values, 0.0, 1.0),
        1.0,
        config.max_displacement_multiplier,
    )
    attention = (
        proximity_values
        * multiplier
        * np.clip(reaction_values, 0.0, 1.0)
        * displacement_multiplier
    )
    attention = np.clip(attention, 0.0, config.max_attention_per_defender)
    valid = (
        np.isfinite(proximity_values)
        & np.isfinite(closing_values)
        & np.isfinite(reaction_values)
        & np.isfinite(displacement_values)
    )
    attention = np.where(valid, attention, np.nan)
    multiplier = np.where(np.isfinite(closing_values), multiplier, np.nan)
    displacement_multiplier = np.where(
        np.isfinite(displacement_values), displacement_multiplier, np.nan
    )
    return pd.DataFrame(
        {
            "velocity_multiplier": multiplier.ravel(),
            "displacement_multiplier": displacement_multiplier.ravel(),
            "attention": attention.ravel(),
        }
    )
