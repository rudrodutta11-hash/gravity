"""Frame-level Football Gravity orchestration."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .attention import (
    closing_velocity,
    defender_attention_score,
    estimate_reaction,
    proximity_score,
)
from .config import AnalysisConfig, AttackingPhaseConfig
from .coordinate_utils import euclidean_distance
from .data_loader import TrackingMatch, resolve_player_name
from .displacement import calculate_defensive_displacement
from .expected_attention import (
    LearnedExpectedGravityModel,
    rule_based_expected_gravity,
)
from .involvements import group_involvements
from .space_created import calculate_space_created_proxy
from .velocity import add_player_velocities, calculate_velocity


@dataclass(frozen=True)
class AnalysisResult:
    """Frame, defender, and involvement outputs for one player."""

    player: str
    team: str
    involvement_filter: str
    expected_gravity_method: str
    frames: pd.DataFrame
    defenders: pd.DataFrame
    involvements: pd.DataFrame


def _ball_columns(
    attack: pd.DataFrame, defense: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    if "ball_x" in attack and "ball_y" in attack:
        ball_x = attack["ball_x"].copy()
        ball_y = attack["ball_y"].copy()
        if "ball_x" in defense and "ball_y" in defense:
            aligned = defense.set_index(["period", "frame"])
            keys = pd.MultiIndex.from_frame(attack[["period", "frame"]])
            fallback_x = aligned["ball_x"].reindex(keys).to_numpy()
            fallback_y = aligned["ball_y"].reindex(keys).to_numpy()
            ball_x = ball_x.fillna(pd.Series(fallback_x, index=ball_x.index))
            ball_y = ball_y.fillna(pd.Series(fallback_y, index=ball_y.index))
        return ball_x, ball_y
    if "ball_x" in defense and "ball_y" in defense:
        aligned = defense.set_index(["period", "frame"])
        keys = pd.MultiIndex.from_frame(attack[["period", "frame"]])
        return (
            pd.Series(aligned["ball_x"].reindex(keys).to_numpy(), index=attack.index),
            pd.Series(aligned["ball_y"].reindex(keys).to_numpy(), index=attack.index),
        )
    return (
        pd.Series(np.nan, index=attack.index, dtype=float),
        pd.Series(np.nan, index=attack.index, dtype=float),
    )


def _distance_decrease_lookback(
    time_s: np.ndarray,
    period: np.ndarray,
    distance: np.ndarray,
    lookback_seconds: float,
) -> np.ndarray:
    result = np.full(len(distance), np.nan, dtype=float)
    for period_value in pd.unique(period):
        indices = np.flatnonzero(period == period_value)
        times = time_s[indices]
        values = distance[indices]
        for local_index, global_index in enumerate(indices):
            target = times[local_index] - lookback_seconds
            prior_local = int(np.searchsorted(times, target, side="right") - 1)
            if 0 <= prior_local < local_index:
                prior_value = values[prior_local]
                current_value = values[local_index]
                if np.isfinite(prior_value) and np.isfinite(current_value):
                    result[global_index] = prior_value - current_value
    return result


def _recent_event_score(
    time_s: np.ndarray,
    period: np.ndarray,
    event: np.ndarray,
    window_seconds: float,
) -> np.ndarray:
    """Linearly decay from the most recent event within the current period."""

    score = np.zeros(len(time_s), dtype=float)
    last_time: float | None = None
    last_period: object | None = None
    for index in range(len(time_s)):
        if period[index] != last_period:
            last_time = None
            last_period = period[index]
        if event[index]:
            last_time = time_s[index]
        if last_time is not None:
            elapsed = time_s[index] - last_time
            if 0 <= elapsed <= window_seconds:
                score[index] = 1.0 - elapsed / window_seconds
    return score


def _normalize_filter(filter_name: str) -> str:
    normalized = filter_name.strip().lower().replace("_", "-")
    aliases = {
        "all": "every",
        "every-valid-frame": "every",
        "attack": "attacking-phase",
        "attacking": "attacking-phase",
        "attackingphase": "attacking-phase",
        "onball": "on-ball",
        "attackinghalf": "attacking-half",
        "nearball": "near-ball",
    }
    normalized = aliases.get(normalized, normalized)
    allowed = {
        "every",
        "attacking-phase",
        "on-ball",
        "attacking-half",
        "near-ball",
    }
    if normalized not in allowed:
        raise ValueError(f"filter must be one of {sorted(allowed)}")
    return normalized


def add_attacking_phase_features(
    frames: pd.DataFrame,
    team: str,
    pitch_length_m: float,
    pitch_width_m: float,
    config: AttackingPhaseConfig | None = None,
) -> pd.DataFrame:
    """Classify attack context, player relevance, and Gravity eligibility.

    Intermittent neutral provider labels remain uncertain and are excluded.
    The coordinate fallback is used only when a provider supplies no
    possession labels at all. Off-ball relevance combines active-zone
    proximity, advanced positioning, runs, and defender attachment; distance
    from the ball is never the sole eligibility rule.
    """

    config = config or AttackingPhaseConfig()
    result = frames.copy()
    provider_known = result["possession_team"].isin(["home", "away"])
    provider_available = bool(provider_known.any())
    provider_team_possession = result["possession_team"].eq(team)
    fallback_team_possession = result["team_possession_proxy"].ge(0.5)
    if provider_available:
        result["team_has_possession"] = provider_team_possession.astype(bool)
        result["possession_is_certain"] = provider_known.astype(bool)
        result["possession_label_source"] = np.where(
            provider_known, "provider", "provider_neutral_or_uncertain"
        )
    else:
        fallback_certain = result["team_possession_proxy"].isin([0.0, 1.0])
        result["team_has_possession"] = (
            fallback_team_possession & fallback_certain
        ).astype(bool)
        result["possession_is_certain"] = fallback_certain.astype(bool)
        result["possession_label_source"] = "coordinate_fallback"

    new_run = (
        result["period"].ne(result["period"].shift())
        | result["team_has_possession"].ne(result["team_has_possession"].shift())
    )
    possession_run = new_run.cumsum()
    start_time = result.groupby(possession_run)["time_s"].transform("first")
    start_ball_x = result.groupby(possession_run)["ball_x"].transform("first")
    result["possession_elapsed_s"] = result["time_s"] - start_time
    result["possession_ball_progress_m"] = result["ball_x"] - start_ball_x

    ball_state = result.get(
        "ball_state", pd.Series("available", index=result.index)
    )
    result["ball_in_play"] = (
        result["ball_x"].between(0.0, pitch_length_m)
        & result["ball_y"].between(0.0, pitch_width_m)
        & ~ball_state.eq("missing")
    )

    result["ball_in_attacking_position"] = (
        result["team_has_possession"]
        & result["ball_x"].ge(
            pitch_length_m * config.attacking_half_start_fraction
        )
    )
    forward_transition = (
        result["possession_ball_progress_m"].ge(config.transition_min_progress_m)
        | result["ball_vx_mps"].ge(config.transition_forward_speed_mps)
    )
    result["attacking_transition"] = (
        result["team_has_possession"]
        & result["possession_is_certain"]
        & result["ball_in_play"]
        & result["possession_elapsed_s"].le(config.transition_window_s)
        & result["ball_x"].ge(
            pitch_length_m * config.transition_min_ball_x_fraction
        )
        & forward_transition
    )
    result["attacking_context_eligible"] = (
        result["team_has_possession"]
        & result["possession_is_certain"]
        & result["ball_in_play"]
        & (
            result["ball_in_attacking_position"]
            | result["attacking_transition"]
        )
    )
    result["attacking_phase_eligible"] = result["attacking_context_eligible"]

    attachment_label = f"{config.defender_attachment_radius_m:g}"
    attachment_column = f"defenders_within_{attachment_label}m"
    if attachment_column in result:
        attached = result[attachment_column].fillna(0).gt(0)
    else:
        attached = result["closest_defender_distance_m"].le(
            config.defender_attachment_radius_m
        )
    result["has_attached_defender"] = attached
    result["near_active_attacking_zone"] = result[
        "attacker_ball_distance_m"
    ].le(config.active_zone_distance_m)
    result["occupies_advanced_lane"] = (
        result["attacker_x"].ge(
            pitch_length_m * config.transition_min_ball_x_fraction
        )
        & result["attacker_x"].ge(
            result["ball_x"] - config.advanced_lane_backtrack_m
        )
    )
    result["pins_defender_in_attacking_half"] = (
        result["attacker_x"].ge(
            pitch_length_m * config.attacking_half_start_fraction
        )
        & result["has_attached_defender"]
    )
    result["threatening_forward_run"] = (
        result["attacker_speed_mps"].ge(config.threatening_run_speed_mps)
        & result["attacker_vx_mps"].ge(
            config.threatening_run_forward_speed_mps
        )
        & (result["has_attached_defender"] | result["closing_defenders"].gt(0))
    )
    result["relevant_off_ball"] = (
        ~result["on_ball"]
        & result["attacking_context_eligible"]
        & (
            result["pins_defender_in_attacking_half"]
            | result["threatening_forward_run"]
            | (
                result["near_active_attacking_zone"]
                & result["occupies_advanced_lane"]
            )
            | (
                result["has_attached_defender"]
                & result["occupies_advanced_lane"]
            )
        )
    )
    result["eligible_on_ball"] = (
        result["on_ball"] & result["attacking_context_eligible"]
    )
    result["is_gravity_eligible"] = (
        result["eligible_on_ball"] | result["relevant_off_ball"]
    )
    result["gravity_state"] = np.select(
        [result["eligible_on_ball"], result["relevant_off_ball"]],
        ["on_ball", "relevant_off_ball"],
        default="not_applicable",
    )
    result["attacking_phase_exclusion_reason"] = np.select(
        [
            ~result["possession_is_certain"],
            ~result["team_has_possession"],
            ~result["ball_in_play"],
            ~result["attacking_context_eligible"],
            ~result["is_gravity_eligible"],
        ],
        [
            "possession_neutral_or_uncertain",
            "team_not_in_possession",
            "ball_not_in_play",
            "ball_not_in_attack_or_forward_transition",
            "player_not_in_active_attacking_structure",
        ],
        default="eligible_gravity_frame",
    )
    return result


def _nearest_ball_distance(
    table: pd.DataFrame,
    players: tuple[str, ...],
    ball_x: pd.Series,
    ball_y: pd.Series,
) -> np.ndarray:
    distances = [
        np.hypot(
            table[f"{player}_x"].to_numpy() - ball_x.to_numpy(),
            table[f"{player}_y"].to_numpy() - ball_y.to_numpy(),
        )
        for player in players
    ]
    if not distances:
        return np.full(len(table), np.nan)
    values = np.column_stack(distances)
    finite = np.isfinite(values)
    result = np.full(len(table), np.nan)
    rows = finite.any(axis=1)
    result[rows] = np.nanmin(values[rows], axis=1)
    return result


def _add_context_features(
    frames: pd.DataFrame,
    attack: pd.DataFrame,
    defense: pd.DataFrame,
    attackers: tuple[str, ...],
    defenders: tuple[str, ...],
    match: TrackingMatch,
) -> pd.DataFrame:
    result = frames.copy()
    result["pitch_length_m"] = match.pitch_length_m
    result["pitch_width_m"] = match.pitch_width_m
    result["distance_to_goal_m"] = np.hypot(
        match.pitch_length_m - result["attacker_x"],
        match.pitch_width_m / 2.0 - result["attacker_y"],
    )
    result["distance_to_touchline_m"] = np.minimum(
        result["attacker_y"], match.pitch_width_m - result["attacker_y"]
    )
    result["centrality"] = np.clip(
        1.0
        - np.abs(result["attacker_y"] - match.pitch_width_m / 2.0)
        / (match.pitch_width_m / 2.0),
        0.0,
        1.0,
    )
    result["attacking_third"] = result["attacker_x"] >= 2 * match.pitch_length_m / 3
    result["penalty_area"] = (
        (result["attacker_x"] >= match.pitch_length_m - 16.5)
        & (
            np.abs(result["attacker_y"] - match.pitch_width_m / 2.0)
            <= 40.32 / 2.0
        )
    )
    result["transition_proxy"] = np.clip(
        0.60 * result["ball_speed_mps"].fillna(0.0) / 20.0
        + 0.40 * np.maximum(result["ball_vx_mps"].fillna(0.0), 0.0) / 12.0,
        0.0,
        1.0,
    )

    keys = ["period", "frame"]
    aligned_defense = result[keys].merge(
        defense[
            [
                *keys,
                *[
                    column
                    for defender in defenders
                    for column in (f"{defender}_x", f"{defender}_y")
                ],
            ]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    attack_nearest = _nearest_ball_distance(
        attack, attackers, result["ball_x"], result["ball_y"]
    )
    defense_nearest = _nearest_ball_distance(
        aligned_defense, defenders, result["ball_x"], result["ball_y"]
    )
    possession = np.full(len(result), 0.5, dtype=float)
    possession[attack_nearest + 0.5 < defense_nearest] = 1.0
    possession[defense_nearest + 0.5 < attack_nearest] = 0.0
    possession[result["on_ball"].to_numpy()] = 1.0
    if "possession_team" in result:
        known_home = result["possession_team"].eq(match.attacking_team)
        known_away = result["possession_team"].isin({"home", "away"}) & ~known_home
        possession[known_home.to_numpy()] = 1.0
        possession[known_away.to_numpy()] = 0.0
    result["team_possession_proxy"] = possession
    result["pitch_zone"] = pd.cut(
        result["attacker_x"],
        bins=[-np.inf, match.pitch_length_m / 3, 2 * match.pitch_length_m / 3, np.inf],
        labels=["defensive_third", "middle_third", "attacking_third"],
    ).astype("object")
    result.loc[result["penalty_area"], "pitch_zone"] = "penalty_area"
    return result


def analyse_player(
    match: TrackingMatch,
    team: str,
    player: str,
    config: AnalysisConfig | None = None,
    involvement_filter: str = "attacking-phase",
    expected_model: LearnedExpectedGravityModel | None = None,
) -> AnalysisResult:
    """Calculate non-negative Raw/Expected Gravity and their signed residual."""

    config = config or AnalysisConfig()
    # Eight metres is the contextual-density anchor used by Expected Gravity.
    # Other audit radii remain fully configurable.
    attention_radii = tuple(
        sorted(
            {
                *config.attention.nearby_distances_m,
                8.0,
                config.attacking_phase.defender_attachment_radius_m,
            }
        )
    )
    team = team.lower()
    if team != match.attacking_team:
        raise ValueError(
            "team must match the attacking_team used to standardize pitch orientation"
        )
    opposing_team = "away" if team == "home" else "home"
    attackers = match.players(team)
    defenders = match.players(opposing_team)
    player = resolve_player_name(player, attackers)
    if not defenders:
        raise ValueError("no opposing players were detected")
    raw_attack = match.team_data(team).copy()
    raw_defense = match.team_data(opposing_team).copy()
    selected_present = raw_attack[[f"{player}_x", f"{player}_y"]].notna().all(axis=1)
    present_indices = np.flatnonzero(selected_present.to_numpy())
    if not present_indices.size:
        raise ValueError(f"selected player {player!r} has no valid tracked positions")
    start_index, end_index = int(present_indices[0]), int(present_indices[-1])
    raw_attack = raw_attack.iloc[start_index : end_index + 1].reset_index(drop=True)
    active_keys = raw_attack[["period", "frame"]]
    raw_defense = active_keys.merge(
        raw_defense, on=["period", "frame"], how="left", validate="one_to_one"
    )
    for table, players_in_table in (
        (raw_attack, attackers),
        (raw_defense, defenders),
    ):
        for tracked_player in players_in_table:
            detected_column = f"{tracked_player}_is_detected"
            if detected_column not in table:
                has_position = table[
                    [f"{tracked_player}_x", f"{tracked_player}_y"]
                ].notna().all(axis=1)
                table[detected_column] = np.where(has_position, True, np.nan)
    attack = add_player_velocities(raw_attack, attackers, config.velocity)
    defense = add_player_velocities(
        raw_defense, defenders, config.velocity
    )
    displacement = calculate_defensive_displacement(
        defense, defenders, config.displacement
    )

    base = attack[
        [
            "frame",
            "time_s",
            "period",
            f"{player}_x",
            f"{player}_y",
            f"{player}_vx",
            f"{player}_vy",
            f"{player}_speed",
            f"{player}_ax",
            f"{player}_ay",
            f"{player}_acceleration",
            f"{player}_is_detected",
        ]
    ].copy()
    base = base.rename(
        columns={
            f"{player}_x": "attacker_x",
            f"{player}_y": "attacker_y",
            f"{player}_vx": "attacker_vx_mps",
            f"{player}_vy": "attacker_vy_mps",
            f"{player}_speed": "attacker_speed_mps",
            f"{player}_ax": "attacker_ax_mps2",
            f"{player}_ay": "attacker_ay_mps2",
            f"{player}_acceleration": "attacker_acceleration_mps2",
            f"{player}_is_detected": "attacker_is_detected",
        }
    )
    base["ball_x"], base["ball_y"] = _ball_columns(attack, defense)
    base["timestamp"] = attack.get("timestamp", attack["time_s"].astype(str))
    base["ball_state"] = attack.get(
        "ball_state",
        pd.Series(
            np.where(base[["ball_x", "ball_y"]].notna().all(axis=1), "available", "missing"),
            index=base.index,
        ),
    )
    base["ball_is_detected"] = attack.get(
        "ball_is_detected",
        pd.Series(
            np.where(base[["ball_x", "ball_y"]].notna().all(axis=1), True, np.nan),
            index=base.index,
        ),
    )
    base["possession_team"] = attack.get(
        "possession_team", pd.Series(None, index=base.index, dtype="object")
    )
    base["possessing_player_id"] = attack.get(
        "possessing_player_id", pd.Series(None, index=base.index, dtype="object")
    )
    ball_velocity = calculate_velocity(
        base["ball_x"],
        base["ball_y"],
        base["time_s"],
        base["period"],
        replace(config.velocity, max_speed_mps=45.0),
    )
    base["ball_vx_mps"] = ball_velocity["vx"]
    base["ball_vy_mps"] = ball_velocity["vy"]
    base["ball_speed_mps"] = ball_velocity["speed"]
    base["attacker_ball_distance_m"] = euclidean_distance(
        base["attacker_x"], base["attacker_y"], base["ball_x"], base["ball_y"]
    )
    proximity_on_ball = (
        base["attacker_ball_distance_m"] <= config.involvement.on_ball_distance_m
    ) & base["attacker_ball_distance_m"].notna()
    known_possessor = base["possessing_player_id"].notna()
    base["on_ball"] = np.where(
        known_possessor,
        base["possessing_player_id"].astype(str) == str(player),
        proximity_on_ball,
    ).astype(bool)
    prior_on_ball = base.groupby("period")["on_ball"].shift(fill_value=False)
    carrying = base["on_ball"] & (
        base["attacker_speed_mps"] >= config.reaction.carry_speed_threshold_mps
    )
    prior_carrying = carrying.groupby(base["period"]).shift(fill_value=False)
    engagement_event = (base["on_ball"] & ~prior_on_ball) | (
        carrying & ~prior_carrying
    )
    release_event = ~base["on_ball"] & prior_on_ball
    base["recent_ball_engagement"] = _recent_event_score(
        base["time_s"].to_numpy(dtype=float),
        base["period"].to_numpy(),
        engagement_event.to_numpy(),
        config.reaction.engagement_window_s,
    )
    base["recent_ball_release"] = _recent_event_score(
        base["time_s"].to_numpy(dtype=float),
        base["period"].to_numpy(),
        release_event.to_numpy(),
        config.reaction.follow_after_release_window_s,
    )

    long_tables: list[pd.DataFrame] = []
    keys = ["period", "frame"]
    for defender in defenders:
        defender_columns = [
            *keys,
            f"{defender}_x",
            f"{defender}_y",
            f"{defender}_vx",
            f"{defender}_vy",
            f"{defender}_speed",
            f"{defender}_ax",
            f"{defender}_ay",
            f"{defender}_acceleration",
            f"{defender}_is_detected",
        ]
        detail = base.merge(
            defense[defender_columns], on=keys, how="left", validate="one_to_one"
        ).rename(
            columns={
                f"{defender}_x": "defender_x",
                f"{defender}_y": "defender_y",
                f"{defender}_vx": "defender_vx",
                f"{defender}_vy": "defender_vy",
                f"{defender}_speed": "defender_speed",
                f"{defender}_ax": "defender_ax",
                f"{defender}_ay": "defender_ay",
                f"{defender}_acceleration": "defender_acceleration",
                f"{defender}_is_detected": "defender_is_detected",
            }
        )
        detail["defender"] = defender
        detail = detail.merge(
            displacement.loc[displacement["defender"] == defender],
            on=[*keys, "defender"],
            how="left",
            validate="one_to_one",
        )
        detail["distance_m"] = euclidean_distance(
            detail["attacker_x"], detail["attacker_y"], detail["defender_x"], detail["defender_y"]
        )
        detail["closing_to_player_mps"] = closing_velocity(
            detail["attacker_x"],
            detail["attacker_y"],
            detail["defender_x"],
            detail["defender_y"],
            detail["defender_vx"],
            detail["defender_vy"],
        )
        detail["closing_to_ball_mps"] = closing_velocity(
            detail["ball_x"],
            detail["ball_y"],
            detail["defender_x"],
            detail["defender_y"],
            detail["defender_vx"],
            detail["defender_vy"],
        )
        detail["distance_decrease_m"] = _distance_decrease_lookback(
            detail["time_s"].to_numpy(dtype=float),
            detail["period"].to_numpy(),
            detail["distance_m"].to_numpy(dtype=float),
            config.reaction.lookback_seconds,
        )
        entry_scores: list[pd.Series] = []
        radius_span = max(attention_radii) - min(attention_radii)
        for radius in attention_radii:
            label = f"{radius:g}"
            inside = detail["distance_m"].le(radius) & detail["distance_m"].notna()
            prior_inside = inside.groupby(detail["period"]).shift(fill_value=False)
            detail[f"within_{label}m"] = inside
            detail[f"entered_{label}m"] = inside & ~prior_inside
            detail[f"exited_{label}m"] = ~inside & prior_inside
            entry_weight = (
                1.0
                if radius_span == 0
                else 1.0
                - 0.75 * (radius - min(attention_radii)) / radius_span
            )
            entry_scores.append(detail[f"entered_{label}m"].astype(float) * entry_weight)
        detail["zone_entry_score"] = pd.concat(entry_scores, axis=1).max(axis=1)
        detail["proximity_score"] = proximity_score(
            detail["distance_m"], config.attention.sigma_m
        )
        follow_score = detail["recent_ball_release"] * np.clip(
            np.maximum(detail["closing_to_player_mps"], 0.0)
            / config.reaction.closing_scale_mps,
            0.0,
            1.0,
        )
        reaction = estimate_reaction(
            detail["closing_to_player_mps"],
            detail["distance_decrease_m"],
            detail["closing_to_ball_mps"],
            detail["on_ball"],
            config.reaction,
            recent_ball_engagement=detail["recent_ball_engagement"],
            normalized_displacement=detail["normalized_displacement"],
            follow_after_release=follow_score,
            zone_entry=detail["zone_entry_score"],
        )
        for column in reaction:
            detail[column] = reaction[column].to_numpy()
        attention = defender_attention_score(
            detail["proximity_score"],
            detail["closing_to_player_mps"],
            detail["reaction_coefficient"],
            config.attention,
            normalized_displacement=detail["normalized_displacement"],
        )
        for column in attention:
            detail[column] = attention[column].to_numpy()
        extrapolated_weight = config.data_confidence.extrapolated_position_weight
        attacker_confidence = np.where(
            detail["attacker_is_detected"].eq(True),
            1.0,
            np.where(detail["attacker_is_detected"].eq(False), extrapolated_weight, 0.0),
        )
        defender_confidence = np.where(
            detail["defender_is_detected"].eq(True),
            1.0,
            np.where(detail["defender_is_detected"].eq(False), extrapolated_weight, 0.0),
        )
        ball_confidence = np.where(
            detail["ball_is_detected"].eq(True),
            1.0,
            np.where(detail["ball_is_detected"].eq(False), extrapolated_weight, 0.75),
        )
        detail["position_confidence_weight"] = (
            np.sqrt(attacker_confidence * defender_confidence)
            * (0.75 + 0.25 * ball_confidence)
        )
        detail["attention_unweighted"] = detail["attention"]
        detail["attention"] = (
            detail["attention_unweighted"] * detail["position_confidence_weight"]
        )
        long_tables.append(detail)

    defender_metrics = pd.concat(long_tables, ignore_index=True)
    defender_metrics["actively_closing"] = (
        defender_metrics["closing_to_player_mps"]
        > config.attention.actively_closing_threshold_mps
    ) & defender_metrics["closing_to_player_mps"].notna()
    defender_metrics["valid_defender"] = defender_metrics[
        ["defender_x", "defender_y", "defender_vx", "defender_vy"]
    ].notna().all(axis=1)
    defender_metrics["tracked_defender"] = defender_metrics[
        ["defender_x", "defender_y"]
    ].notna().all(axis=1)
    defender_metrics["directly_detected_defender"] = (
        defender_metrics["tracked_defender"]
        & defender_metrics["defender_is_detected"].eq(True)
    )
    defender_metrics["relevant_defender"] = (
        defender_metrics["distance_m"]
        <= config.data_confidence.relevant_defender_radius_m
    ) | (
        defender_metrics["actively_closing"]
        & defender_metrics["distance_m"].le(
            2.0 * config.data_confidence.relevant_defender_radius_m
        )
    )
    defender_metrics["directly_detected_relevant_defender"] = (
        defender_metrics["relevant_defender"]
        & defender_metrics["defender_is_detected"].eq(True)
    )
    dynamic_commitment = (
        (
            defender_metrics["actively_closing"]
            & defender_metrics["reaction_coefficient"].ge(0.30)
        )
        | defender_metrics["reaction_coefficient"].ge(0.50)
        | defender_metrics["normalized_displacement"].ge(0.45)
    )
    defender_metrics["defender_committed"] = (
        defender_metrics["relevant_defender"]
        & defender_metrics["tracked_defender"]
        & defender_metrics["distance_m"].le(
            config.data_confidence.relevant_defender_radius_m
        )
        & defender_metrics["attention_unweighted"].ge(0.08)
        & dynamic_commitment
    )

    aggregation: dict[str, tuple[str, str]] = {
        "raw_gravity_candidate": ("attention", "sum"),
        "raw_gravity_candidate_unweighted": ("attention_unweighted", "sum"),
        "closest_defender_distance_m": ("distance_m", "min"),
        "closing_defenders": ("actively_closing", "sum"),
        "committed_defenders": ("defender_committed", "sum"),
        "max_individual_attention": ("attention", "max"),
        "average_defender_attention": ("attention", "mean"),
        "valid_defenders": ("valid_defender", "sum"),
        "tracked_defenders": ("tracked_defender", "sum"),
        "directly_detected_defenders": ("directly_detected_defender", "sum"),
        "relevant_defenders": ("relevant_defender", "sum"),
        "directly_detected_relevant_defenders": (
            "directly_detected_relevant_defender",
            "sum",
        ),
        "mean_position_confidence_weight": ("position_confidence_weight", "mean"),
        "mean_reaction_coefficient": ("reaction_coefficient", "mean"),
        "mean_normalized_displacement": ("normalized_displacement", "mean"),
        "mean_local_displacement_m": ("local_displacement_m", "mean"),
        "mean_structural_displacement_m": ("structural_displacement_m", "mean"),
        "defensive_centroid_x": ("defensive_centroid_x", "mean"),
        "defensive_centroid_y": ("defensive_centroid_y", "mean"),
        "defensive_compactness_m": ("defensive_compactness_m", "mean"),
    }
    reaction_components = [
        column
        for column in defender_metrics
        if column.startswith("reaction_") and column.endswith("_component")
    ]
    for column in reaction_components:
        aggregation[f"mean_{column}"] = (column, "mean")
    for radius in attention_radii:
        label = f"{radius:g}"
        aggregation[f"defenders_within_{label}m"] = (f"within_{label}m", "sum")
        aggregation[f"defenders_entering_{label}m"] = (f"entered_{label}m", "sum")
        aggregation[f"defenders_exiting_{label}m"] = (f"exited_{label}m", "sum")
    frame_aggregates = defender_metrics.groupby(keys, as_index=False).agg(**aggregation)
    valid_attention_counts = defender_metrics.groupby(keys)["attention"].count()
    invalid_groups = valid_attention_counts[valid_attention_counts == 0].index
    if len(invalid_groups):
        aggregate_index = pd.MultiIndex.from_frame(frame_aggregates[keys])
        frame_aggregates.loc[
            aggregate_index.isin(invalid_groups), "raw_gravity_candidate"
        ] = np.nan
        frame_aggregates.loc[
            aggregate_index.isin(invalid_groups), "raw_gravity_candidate_unweighted"
        ] = np.nan

    frames = base.merge(frame_aggregates, on=keys, how="left", validate="one_to_one")
    centroid_velocity = calculate_velocity(
        frames["defensive_centroid_x"],
        frames["defensive_centroid_y"],
        frames["time_s"],
        frames["period"],
        config.velocity,
    )
    frames["defensive_block_vx_mps"] = centroid_velocity["vx"]
    frames["defensive_block_vy_mps"] = centroid_velocity["vy"]
    frames["defensive_block_speed_mps"] = centroid_velocity["speed"]
    frames["attacking_half"] = frames["attacker_x"] >= match.pitch_length_m / 2.0
    frames["near_ball"] = (
        frames["attacker_ball_distance_m"] <= config.involvement.near_ball_distance_m
    ) & frames["attacker_ball_distance_m"].notna()
    frames["valid_frame"] = (
        frames[["attacker_x", "attacker_y"]].notna().all(axis=1)
        & frames["raw_gravity_candidate"].notna()
        & (frames["valid_defenders"] > 0)
    )
    frames["expected_defender_count"] = frames.groupby("period")[
        "tracked_defenders"
    ].transform("max")
    frames["missing_defender_fraction"] = np.clip(
        1.0
        - frames["tracked_defenders"]
        / frames["expected_defender_count"].replace(0, np.nan),
        0.0,
        1.0,
    )
    frames["relevant_defender_direct_detection_percentage"] = np.where(
        frames["relevant_defenders"] > 0,
        100.0
        * frames["directly_detected_relevant_defenders"]
        / frames["relevant_defenders"],
        np.nan,
    )
    attacker_detected = frames["attacker_is_detected"].eq(True).astype(float)
    attacker_observed = frames["attacker_is_detected"].isin([True, False]).astype(float)
    frames["directly_detected_player_percentage"] = np.where(
        attacker_observed + frames["relevant_defenders"] > 0,
        100.0
        * (attacker_detected + frames["directly_detected_relevant_defenders"])
        / (attacker_observed + frames["relevant_defenders"]),
        np.nan,
    )
    extrapolated_weight = config.data_confidence.extrapolated_position_weight
    attacker_confidence = np.where(
        frames["attacker_is_detected"].eq(True),
        1.0,
        np.where(frames["attacker_is_detected"].eq(False), extrapolated_weight, 0.0),
    )
    relevant_confidence = np.where(
        frames["relevant_defenders"] > 0,
        (
            frames["directly_detected_relevant_defenders"]
            + extrapolated_weight
            * (
                frames["relevant_defenders"]
                - frames["directly_detected_relevant_defenders"]
            )
        )
        / frames["relevant_defenders"].replace(0, np.nan),
        frames["mean_position_confidence_weight"].fillna(0.0),
    )
    ball_confidence = np.where(
        frames["ball_is_detected"].eq(True),
        1.0,
        np.where(frames["ball_is_detected"].eq(False), extrapolated_weight, 0.5),
    )
    frames["frame_data_confidence"] = np.nanmean(
        np.column_stack([attacker_confidence, relevant_confidence, ball_confidence]),
        axis=1,
    )
    frames["low_confidence_frame"] = (
        frames["frame_data_confidence"]
        < config.data_confidence.minimum_high_confidence_score
    ) | (
        frames["directly_detected_player_percentage"]
        < config.data_confidence.minimum_direct_detection_percentage
    ) | (
        frames["missing_defender_fraction"]
        > config.data_confidence.maximum_missing_defender_fraction
    )
    frames["confidence_flag"] = np.select(
        [
            frames["missing_defender_fraction"]
            > config.data_confidence.maximum_missing_defender_fraction,
            frames["directly_detected_player_percentage"]
            < config.data_confidence.minimum_direct_detection_percentage,
            frames["frame_data_confidence"]
            < config.data_confidence.minimum_high_confidence_score,
        ],
        ["too_many_missing_defenders", "too_many_extrapolated_positions", "low_weighted_confidence"],
        default="high_confidence",
    )
    frames = _add_context_features(
        frames, attack, defense, attackers, defenders, match
    )
    frames = add_attacking_phase_features(
        frames,
        team,
        match.pitch_length_m,
        match.pitch_width_m,
        config.attacking_phase,
    )
    rule_expected = rule_based_expected_gravity(frames, config.expected_gravity)
    for column in rule_expected:
        target_column = (
            "rule_expected_gravity" if column == "expected_gravity" else column
        )
        frames[target_column] = rule_expected[column].to_numpy()
    if expected_model is None:
        expected_values = frames["rule_expected_gravity"]
        expected_method = "rule_based"
    else:
        expected_values = expected_model.predict(frames)
        expected_method = f"learned_{expected_model.model_type}"
    score_eligible = frames["valid_frame"] & frames["is_gravity_eligible"]
    frames["raw_gravity"] = np.where(
        score_eligible,
        np.clip(frames["raw_gravity_candidate"], 0.0, None),
        np.nan,
    )
    frames["raw_gravity_unweighted"] = np.where(
        score_eligible,
        np.clip(frames["raw_gravity_candidate_unweighted"], 0.0, None),
        np.nan,
    )
    frames["expected_gravity"] = np.where(
        score_eligible,
        np.clip(expected_values, 0.0, None),
        np.nan,
    )
    frames["gravity_above_expectation"] = (
        frames["raw_gravity"] - frames["expected_gravity"]
    )
    frames["gravity_above_expectation_unweighted"] = (
        frames["raw_gravity_unweighted"] - frames["expected_gravity"]
    )

    teammates = tuple(attacker for attacker in attackers if attacker != player)
    space_proxy = calculate_space_created_proxy(
        attack, defense, teammates, defenders, config.space_created
    )
    frames = frames.merge(space_proxy, on=keys, how="left", validate="one_to_one")
    normalized_filter = _normalize_filter(involvement_filter)
    filter_mask = {
        "every": frames["is_gravity_eligible"],
        "attacking-phase": frames["is_gravity_eligible"],
        "on-ball": frames["is_gravity_eligible"] & frames["on_ball"],
        "attacking-half": (
            frames["is_gravity_eligible"] & frames["attacking_half"]
        ),
        "near-ball": frames["is_gravity_eligible"] & frames["near_ball"],
    }[normalized_filter]
    frames["included"] = (
        frames["valid_frame"] & frames["is_gravity_eligible"] & filter_mask
    )
    frames = frames.sort_values(keys).reset_index(drop=True)
    involvements = group_involvements(frames, config.involvement_windows)

    return AnalysisResult(
        player=player,
        team=team,
        involvement_filter=normalized_filter,
        expected_gravity_method=expected_method,
        frames=frames,
        defenders=defender_metrics.sort_values([*keys, "defender"]).reset_index(drop=True),
        involvements=involvements,
    )
