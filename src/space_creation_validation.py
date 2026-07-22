"""Validation of defensive resource consumption and teammate space creation.

This module does not alter Raw Gravity. It treats completed Gravity
involvements as predictors and constructs separate, auditable spatial
outcomes around each involvement peak.
"""

from __future__ import annotations

import json
import math
import zlib
import gc
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .adapters.skillcorner import SkillCornerAdapter
from .gravity import analyse_player
from .predictive_value import benjamini_hochberg


PRIMARY_SPACE_OUTCOMES: tuple[str, ...] = (
    "max_teammate_nearest_defender_gain_m",
    "mean_teammate_density_5m_reduction",
    "defender_reallocation_score",
    "max_passing_lane_openness_gain_m",
    "measurable_teammate_space_created",
)

BINARY_SPACE_OUTCOMES = {"measurable_teammate_space_created"}

OUTCOME_LABELS = {
    "max_teammate_nearest_defender_gain_m": "Maximum teammate nearest-defender gain (m)",
    "mean_teammate_density_5m_reduction": "Mean teammate 5 m density reduction",
    "defender_reallocation_score": "Overlap-adjusted defender reallocation score",
    "measurable_teammate_space_created": "Measurable attributed teammate-space creation",
    "max_passing_lane_openness_gain_m": "Maximum passing-lane openness gain (m, proxy)",
    "space_exploited": "Created space subsequently exploited (proxy)",
}


@dataclass(frozen=True)
class SpaceCreationValidationConfig:
    """Pre-specified spatial windows, thresholds, and model requirements."""

    before_seconds: float = 1.0
    reaction_before_seconds: float = 0.5
    after_seconds: float = 1.0
    exploitation_seconds: float = 3.0
    meaningful_nearest_gain_m: float = 0.75
    persistent_nearest_gain_m: float = 0.30
    meaningful_lane_gain_m: float = 0.75
    material_attention_threshold: float = 0.08
    material_attention_share: float = 0.15
    prior_responsibility_radius_m: float = 12.0
    match_caliper: float = 1.5
    bootstrap_iterations: int = 500
    minimum_model_rows: int = 500
    minimum_binary_events: int = 40
    random_seed: int = 20260717


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .isin({"1", "true", "yes"})
    )


def _safe_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    if not all(np.isfinite([*a, *b])):
        return float("nan")
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _nearest_frame_location(
    table: pd.DataFrame, period: int, peak_location: int, offset_seconds: float
) -> int | None:
    """Return the closest same-period frame to a peak-relative timestamp."""

    period_locations = np.flatnonzero(table["period"].to_numpy(dtype=int) == int(period))
    if not len(period_locations):
        return None
    target = float(table.iloc[peak_location]["time_s"]) + float(offset_seconds)
    times = table.iloc[period_locations]["time_s"].to_numpy(dtype=float)
    local = int(np.searchsorted(times, target))
    choices = [value for value in (local - 1, local) if 0 <= value < len(times)]
    if not choices:
        return None
    best = min(choices, key=lambda value: abs(times[value] - target))
    if abs(times[best] - target) > 0.25:
        return None
    return int(period_locations[best])


def _position(table: pd.DataFrame, location: int | None, player: str) -> tuple[float, float]:
    if location is None:
        return (float("nan"), float("nan"))
    return (
        float(table.iloc[location].get(f"{player}_x", np.nan)),
        float(table.iloc[location].get(f"{player}_y", np.nan)),
    )


def _detected(table: pd.DataFrame, location: int | None, player: str) -> float:
    if location is None:
        return float("nan")
    value = table.iloc[location].get(f"{player}_is_detected", np.nan)
    if pd.isna(value):
        return float("nan")
    return float(bool(value))


def _defender_distances(
    point: tuple[float, float],
    defense: pd.DataFrame,
    location: int | None,
    defenders: Iterable[str],
) -> np.ndarray:
    if location is None or not all(np.isfinite(point)):
        return np.array([], dtype=float)
    values = [
        _safe_distance(point, _position(defense, location, defender))
        for defender in defenders
    ]
    return np.asarray([value for value in values if np.isfinite(value)], dtype=float)


def _nearest_metrics(distances: np.ndarray) -> tuple[float, float, int, int, int, float]:
    if not len(distances):
        return (np.nan, np.nan, 0, 0, 0, np.nan)
    ordered = np.sort(distances)
    nearest = float(ordered[0])
    second = float(ordered[1]) if len(ordered) > 1 else np.nan
    pressure = float(np.exp(-ordered / 5.0).sum())
    return (
        nearest,
        second,
        int((ordered <= 3.0).sum()),
        int((ordered <= 5.0).sum()),
        int((ordered <= 8.0).sum()),
        pressure,
    )


def _centroid(points: Iterable[tuple[float, float]]) -> tuple[float, float]:
    finite = np.asarray(
        [point for point in points if all(np.isfinite(point))], dtype=float
    )
    if not len(finite):
        return (float("nan"), float("nan"))
    value = finite.mean(axis=0)
    return (float(value[0]), float(value[1]))


def passing_lane_openness(
    ball: tuple[float, float],
    teammate: tuple[float, float],
    defender_positions: Iterable[tuple[float, float]],
    cap_m: float = 15.0,
) -> float:
    """Minimum defender distance to the interior of the ball-teammate segment."""

    if not all(np.isfinite([*ball, *teammate])):
        return float("nan")
    start = np.asarray(ball, dtype=float)
    end = np.asarray(teammate, dtype=float)
    segment = end - start
    length_squared = float(segment @ segment)
    if length_squared < 1e-9:
        return float("nan")
    distances: list[float] = []
    for position in defender_positions:
        if not all(np.isfinite(position)):
            continue
        point = np.asarray(position, dtype=float)
        projection = float((point - start) @ segment / length_squared)
        if 0.05 <= projection <= 0.95:
            distances.append(float(np.linalg.norm(point - (start + projection * segment))))
    return min(cap_m, min(distances)) if distances else cap_m


def movement_away_from_prior_responsibility(
    defender_before: tuple[float, float],
    defender_peak: tuple[float, float],
    teammate_before: tuple[float, float],
) -> float:
    """Project defender movement onto the direction away from a prior teammate."""

    if not all(np.isfinite([*defender_before, *defender_peak, *teammate_before])):
        return float("nan")
    away = np.asarray(defender_before) - np.asarray(teammate_before)
    norm = float(np.linalg.norm(away))
    if norm < 1e-9:
        return 0.0
    movement = np.asarray(defender_peak) - np.asarray(defender_before)
    return float(movement @ (away / norm))


def defender_reallocation_score(
    selected_closing_m: float,
    movement_away_m: float,
    teammate_space_gain_m: float,
    persistent: bool,
    confidence: float,
) -> float:
    """Transparent diagnostic for a defender leaving one task for another."""

    components = (
        0.35 * np.clip(np.nan_to_num(selected_closing_m) / 2.0, 0.0, 1.0)
        + 0.25 * np.clip(np.nan_to_num(movement_away_m) / 2.0, 0.0, 1.0)
        + 0.25 * np.clip(np.nan_to_num(teammate_space_gain_m) / 2.0, 0.0, 1.0)
        + 0.15 * float(bool(persistent))
    )
    return float(np.clip(components * np.nan_to_num(confidence, nan=0.0), 0.0, 1.0))


def measurable_space_created(
    nearest_gain_m: float,
    persistent_gain_m: float,
    density_5m_reduction: float,
    lane_gain_m: float,
    affected_by_contributor: bool,
    config: SpaceCreationValidationConfig | None = None,
) -> bool:
    """Pre-specified binary teammate-space criterion."""

    config = config or SpaceCreationValidationConfig()
    if not affected_by_contributor:
        return False
    persistent = np.isfinite(persistent_gain_m) and (
        persistent_gain_m >= config.persistent_nearest_gain_m
    )
    geometric = (
        np.isfinite(nearest_gain_m)
        and nearest_gain_m >= config.meaningful_nearest_gain_m
        and persistent
    )
    density = np.isfinite(density_5m_reduction) and density_5m_reduction >= 1.0
    lane = (
        np.isfinite(lane_gain_m)
        and lane_gain_m >= config.meaningful_lane_gain_m
        and persistent
    )
    return bool(geometric or density or lane)


def _zone_label(x: float, y: float, pitch_length: float, pitch_width: float) -> str:
    longitudinal = (
        "defensive_third"
        if x < pitch_length / 3.0
        else "middle_third"
        if x < 2.0 * pitch_length / 3.0
        else "attacking_third"
    )
    lateral = "left" if y < pitch_width / 3.0 else "right" if y > 2.0 * pitch_width / 3.0 else "centre"
    return f"{lateral}_{longitudinal}"


def _phase_context(phases: pd.DataFrame, period: int, frame: int, team_id: str) -> dict[str, Any]:
    candidates = phases.loc[
        phases["period"].astype(int).eq(int(period))
        & phases["frame_start"].le(frame)
        & phases["frame_end"].ge(frame)
        & phases["team_in_possession_id"].astype("Int64").astype(str).eq(str(team_id))
    ]
    if candidates.empty:
        return {"phase_type": "unknown", "transition": False, "set_piece": False}
    row = candidates.iloc[-1]
    phase = str(row.get("team_in_possession_phase_type", "unknown"))
    return {
        "phase_type": phase,
        "transition": phase in {"transition", "quick_break", "direct"},
        "set_piece": phase == "set_play",
    }


def _possession_keys(table: pd.DataFrame, match_id: str, team: str) -> np.ndarray:
    labels = table["possession_team"].fillna("uncertain").astype(str)
    new = table["period"].ne(table["period"].shift()) | labels.ne(labels.shift())
    run = new.cumsum()
    starts = table.groupby(run)["frame"].transform("first")
    ends = table.groupby(run)["frame"].transform("last")
    return np.asarray(
        [
            f"{match_id}:{team}:{int(period)}:{int(start)}:{int(end)}"
            for period, start, end in zip(table["period"], starts, ends)
        ],
        dtype=object,
    )


def _received_lookup(events: pd.DataFrame, team_id: str) -> dict[tuple[int, str], np.ndarray]:
    if events.empty:
        return {}
    table = events.copy()
    table["received_in_space"] = _as_bool(table["received_in_space"])
    table["occurrence_frame"] = pd.to_numeric(table["frame_end"], errors="coerce").fillna(
        pd.to_numeric(table["frame_start"], errors="coerce")
    )
    table = table.loc[
        table["team_id"].astype("Int64").astype(str).eq(str(team_id))
        & table["received_in_space"]
        & table["player_id"].notna()
        & table["occurrence_frame"].notna()
    ]
    return {
        (int(period), str(int(player_id))): np.sort(group["occurrence_frame"].to_numpy(dtype=int))
        for (period, player_id), group in table.groupby(["period", "player_id"])
    }


def _received_between(
    lookup: dict[tuple[int, str], np.ndarray],
    period: int,
    player: str,
    start_frame: int,
    end_frame: int,
) -> bool:
    frames = lookup.get((int(period), str(player)), np.array([], dtype=int))
    if not len(frames):
        return False
    location = int(np.searchsorted(frames, start_frame, side="right"))
    return bool(location < len(frames) and int(frames[location]) <= int(end_frame))


def _snapshot(
    attack: pd.DataFrame,
    defense: pd.DataFrame,
    before_location: int,
    peak_location: int,
    attackers: Iterable[str],
    defenders: Iterable[str],
    contributor_ids: Iterable[str],
    affected_ids: Iterable[str],
) -> str:
    def points(table: pd.DataFrame, location: int, players: Iterable[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for player in players:
            x, y = _position(table, location, player)
            if np.isfinite(x) and np.isfinite(y):
                rows.append({"id": str(player), "x": round(x, 3), "y": round(y, 3)})
        return rows

    payload = {
        "before": {
            "attackers": points(attack, before_location, attackers),
            "defenders": points(defense, before_location, defenders),
            "ball": [
                round(float(attack.iloc[before_location]["ball_x"]), 3),
                round(float(attack.iloc[before_location]["ball_y"]), 3),
            ],
        },
        "peak": {
            "attackers": points(attack, peak_location, attackers),
            "defenders": points(defense, peak_location, defenders),
            "ball": [
                round(float(attack.iloc[peak_location]["ball_x"]), 3),
                round(float(attack.iloc[peak_location]["ball_y"]), 3),
            ],
        },
        "contributors": sorted(set(map(str, contributor_ids))),
        "affected_teammates": sorted(set(map(str, affected_ids))),
    }
    return json.dumps(payload, separators=(",", ":"))


def _process_player(
    match: Any,
    team: str,
    player_id: str,
    player_name: str,
    position: str,
    position_group: str,
    phases: pd.DataFrame,
    events: pd.DataFrame,
    config: SpaceCreationValidationConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct teammate, defender-link, and involvement rows for one player."""

    result = analyse_player(match, team, player_id)
    attack = match.team_data(team).sort_values(["period", "frame"]).reset_index(drop=True)
    defending_team = "away" if team == "home" else "home"
    defense = match.team_data(defending_team).sort_values(["period", "frame"]).reset_index(drop=True)
    attackers = tuple(match.players(team))
    defenders = tuple(match.players(defending_team))
    teammates = tuple(value for value in attackers if str(value) != str(player_id))
    team_id = str(
        match.player_metadata.loc[
            match.player_metadata["player_id"].astype(str).eq(str(player_id)), "team_id"
        ].iloc[0]
    )
    received = _received_lookup(events, team_id)
    keys = pd.MultiIndex.from_frame(attack[["period", "frame"]])
    key_to_location = {key: index for index, key in enumerate(keys)}
    possession_keys = _possession_keys(attack, str(match.match_id), team)
    team_possession_strength = float(
        attack["possession_team"].fillna("uncertain").astype(str).eq(team).mean()
    )
    teammate_rows: list[dict[str, Any]] = []
    link_rows: list[dict[str, Any]] = []
    involvement_rows: list[dict[str, Any]] = []

    for involvement in result.involvements.itertuples(index=False):
        period = int(involvement.period)
        peak_frame = int(involvement.peak_frame)
        peak_location = key_to_location.get((period, peak_frame))
        if peak_location is None:
            continue
        before_location = _nearest_frame_location(
            attack, period, peak_location, -config.before_seconds
        )
        reaction_before_location = _nearest_frame_location(
            attack, period, peak_location, -config.reaction_before_seconds
        )
        after_location = _nearest_frame_location(
            attack, period, peak_location, config.after_seconds
        )
        exploitation_location = _nearest_frame_location(
            attack, period, peak_location, config.exploitation_seconds
        )
        if before_location is None or reaction_before_location is None or after_location is None:
            continue
        uid = f"{match.match_id}:{team}:{player_id}:{period}:{int(involvement.start_frame)}:{int(involvement.end_frame)}"
        peak_frame_row = result.frames.loc[
            result.frames["period"].astype(int).eq(period)
            & result.frames["frame"].astype(int).eq(peak_frame)
        ]
        if peak_frame_row.empty:
            continue
        peak_context = peak_frame_row.iloc[0]
        phase = _phase_context(phases, period, peak_frame, team_id)
        defender_detail = result.defenders.loc[
            result.defenders["period"].astype(int).eq(period)
            & result.defenders["frame"].astype(int).eq(peak_frame)
        ].copy()
        total_attention = float(defender_detail["attention"].fillna(0.0).sum())
        attention_share = np.where(
            total_attention > 1e-9,
            defender_detail["attention"].fillna(0.0) / total_attention,
            0.0,
        )
        material = defender_detail["defender_committed"].fillna(False) | (
            defender_detail["attention_unweighted"].fillna(0.0).ge(
                config.material_attention_threshold
            )
            & pd.Series(attention_share, index=defender_detail.index).ge(
                config.material_attention_share
            )
        )
        contributors = defender_detail.loc[material].copy()
        contributor_ids = contributors["defender"].astype(str).tolist()

        defender_positions_before = [
            _position(defense, before_location, defender) for defender in defenders
        ]
        defender_positions_peak = [
            _position(defense, peak_location, defender) for defender in defenders
        ]
        centroid_before = _centroid(defender_positions_before)
        centroid_peak = _centroid(defender_positions_peak)
        ball_before = (
            float(attack.iloc[before_location]["ball_x"]),
            float(attack.iloc[before_location]["ball_y"]),
        )
        ball_peak = (
            float(attack.iloc[peak_location]["ball_x"]),
            float(attack.iloc[peak_location]["ball_y"]),
        )
        teammate_metrics: dict[str, dict[str, Any]] = {}
        for teammate in teammates:
            before = _position(attack, before_location, teammate)
            peak = _position(attack, peak_location, teammate)
            after = _position(attack, after_location, teammate)
            if not all(np.isfinite([*before, *peak])):
                continue
            before_distance = _defender_distances(before, defense, before_location, defenders)
            peak_distance = _defender_distances(peak, defense, peak_location, defenders)
            after_distance = _defender_distances(after, defense, after_location, defenders)
            b_near, b_second, b3, b5, b8, b_pressure = _nearest_metrics(before_distance)
            p_near, p_second, p3, p5, p8, p_pressure = _nearest_metrics(peak_distance)
            a_near, a_second, a3, a5, a8, a_pressure = _nearest_metrics(after_distance)
            lane_before = passing_lane_openness(ball_before, before, defender_positions_before)
            lane_peak = passing_lane_openness(ball_peak, peak, defender_positions_peak)
            end_location = exploitation_location if exploitation_location is not None else after_location
            future = attack.iloc[peak_location + 1 : end_location + 1]
            teammate_x = future.get(f"{teammate}_x", pd.Series(dtype=float))
            teammate_y = future.get(f"{teammate}_y", pd.Series(dtype=float))
            ball_near = bool(
                (
                    np.hypot(teammate_x - future["ball_x"], teammate_y - future["ball_y"])
                    <= 5.0
                ).fillna(False).any()
            ) if not future.empty else False
            received_in_space = _received_between(
                received,
                period,
                str(teammate),
                peak_frame,
                int(attack.iloc[end_location]["frame"]),
            )
            between_before = sum(
                1
                for x, y in defender_positions_before
                if np.isfinite(x) and x > before[0] and abs(y - before[1]) <= 10.0
            )
            between_peak = sum(
                1
                for x, y in defender_positions_peak
                if np.isfinite(x) and x > peak[0] and abs(y - peak[1]) <= 10.0
            )
            metrics = {
                "nearest_defender_before_m": b_near,
                "nearest_defender_peak_m": p_near,
                "nearest_defender_after_1s_m": a_near,
                "nearest_defender_gain_m": p_near - b_near,
                "persistent_nearest_defender_gain_m": a_near - b_near,
                "second_nearest_before_m": b_second,
                "second_nearest_peak_m": p_second,
                "second_nearest_gain_m": p_second - b_second,
                "density_3m_before": b3,
                "density_3m_peak": p3,
                "density_3m_reduction": b3 - p3,
                "density_5m_before": b5,
                "density_5m_peak": p5,
                "density_5m_reduction": b5 - p5,
                "density_8m_before": b8,
                "density_8m_peak": p8,
                "density_8m_reduction": b8 - p8,
                "pressure_proxy_before": b_pressure,
                "pressure_proxy_peak": p_pressure,
                "pressure_proxy_reduction": b_pressure - p_pressure,
                "passing_lane_openness_before_m": lane_before,
                "passing_lane_openness_peak_m": lane_peak,
                "passing_lane_openness_gain_m": lane_peak - lane_before,
                "distance_to_defensive_centroid_before_m": _safe_distance(before, centroid_before),
                "distance_to_defensive_centroid_peak_m": _safe_distance(peak, centroid_peak),
                "defenders_between_teammate_and_goal_before": between_before,
                "defenders_between_teammate_and_goal_peak": between_peak,
                "open_space_gain_toward_goal": max(0.0, p_near - b_near)
                * (0.5 + 0.5 * peak[0] / match.pitch_length_m),
                "space_exploited_tracking_proxy": ball_near,
                "space_exploited_received_in_space": received_in_space,
                "space_exploited": bool(ball_near or received_in_space),
                "teammate_x_before": before[0],
                "teammate_y_before": before[1],
                "teammate_x_peak": peak[0],
                "teammate_y_peak": peak[1],
                "teammate_detected_before": _detected(attack, before_location, teammate),
                "teammate_detected_peak": _detected(attack, peak_location, teammate),
            }
            teammate_metrics[str(teammate)] = metrics
            teammate_rows.append(
                {
                    "involvement_uid": uid,
                    "match_id": str(match.match_id),
                    "team": team,
                    "selected_player_id": str(player_id),
                    "selected_player": player_name,
                    "position_group": position_group,
                    "period": period,
                    "start_frame": int(involvement.start_frame),
                    "end_frame": int(involvement.end_frame),
                    "peak_frame": peak_frame,
                    "teammate_id": str(teammate),
                    **metrics,
                }
            )

        selected_before = _position(attack, reaction_before_location, str(player_id))
        selected_peak = _position(attack, peak_location, str(player_id))
        for contributor in contributors.itertuples(index=False):
            defender = str(contributor.defender)
            defender_before = _position(defense, reaction_before_location, defender)
            defender_peak = _position(defense, peak_location, defender)
            if not all(np.isfinite([*defender_before, *defender_peak])) or not teammate_metrics:
                continue
            prior_teammate = min(
                teammate_metrics,
                key=lambda value: _safe_distance(
                    defender_before, _position(attack, reaction_before_location, value)
                ),
            )
            prior_teammate_position = _position(attack, reaction_before_location, prior_teammate)
            prior_distance = _safe_distance(defender_before, prior_teammate_position)
            responsibility_type = (
                "teammate"
                if prior_distance <= config.prior_responsibility_radius_m
                else "zone"
            )
            metrics = teammate_metrics[prior_teammate]
            selected_closing = _safe_distance(defender_before, selected_before) - _safe_distance(
                defender_peak, selected_peak
            )
            moved_away = movement_away_from_prior_responsibility(
                defender_before, defender_peak, prior_teammate_position
            )
            persistent = metrics["persistent_nearest_defender_gain_m"] >= config.persistent_nearest_gain_m
            confidence = float(getattr(contributor, "position_confidence_weight", np.nan))
            raw_score = defender_reallocation_score(
                selected_closing,
                moved_away,
                metrics["nearest_defender_gain_m"],
                persistent,
                confidence,
            )
            link_rows.append(
                {
                    "involvement_uid": uid,
                    "match_id": str(match.match_id),
                    "team": team,
                    "selected_player_id": str(player_id),
                    "period": period,
                    "peak_frame": peak_frame,
                    "contributing_defender_id": defender,
                    "affected_teammate_id": prior_teammate,
                    "prior_responsibility_type": responsibility_type,
                    "prior_responsibility_zone": _zone_label(
                        prior_teammate_position[0],
                        prior_teammate_position[1],
                        match.pitch_length_m,
                        match.pitch_width_m,
                    ),
                    "prior_responsibility_distance_m": prior_distance,
                    "selected_player_closing_m": selected_closing,
                    "defender_movement_away_m": moved_away,
                    "teammate_nearest_defender_gain_m": metrics["nearest_defender_gain_m"],
                    "persistent_gain": persistent,
                    "raw_reallocation_score": raw_score,
                    "defender_attention": float(getattr(contributor, "attention", np.nan)),
                    "reaction_coefficient": float(getattr(contributor, "reaction_coefficient", np.nan)),
                    "closing_to_player_mps": float(getattr(contributor, "closing_to_player_mps", np.nan)),
                    "normalized_displacement": float(getattr(contributor, "normalized_displacement", np.nan)),
                    "position_confidence": confidence,
                    "defender_x_before": defender_before[0],
                    "defender_y_before": defender_before[1],
                    "defender_x_peak": defender_peak[0],
                    "defender_y_peak": defender_peak[1],
                }
            )

        gain_values = [row["nearest_defender_gain_m"] for row in teammate_metrics.values()]
        density_values = [row["density_5m_reduction"] for row in teammate_metrics.values()]
        lane_values = [row["passing_lane_openness_gain_m"] for row in teammate_metrics.values()]
        affected_ids = [row["affected_teammate_id"] for row in link_rows if row["involvement_uid"] == uid]
        involvement_rows.append(
            {
                "involvement_uid": uid,
                "match_id": str(match.match_id),
                "team": team,
                "player_id": str(player_id),
                "player": player_name,
                "position": position,
                "position_group": position_group,
                "period": period,
                "start_frame": int(involvement.start_frame),
                "end_frame": int(involvement.end_frame),
                "peak_frame": peak_frame,
                "peak_time_s": float(involvement.peak_time_s),
                "involvement_state": str(involvement.involvement_state),
                "duration_s": float(involvement.duration_s),
                "mean_raw_gravity": float(involvement.mean_raw_gravity),
                "peak_raw_gravity": float(involvement.peak_raw_gravity),
                "raw_gravity_auc": float(involvement.raw_gravity_auc),
                "mean_data_confidence": float(involvement.mean_data_confidence),
                "phase_type": phase["phase_type"],
                "transition_phase": phase["transition"],
                "set_piece": phase["set_piece"],
                "team_possession_strength": team_possession_strength,
                "possession_key": str(possession_keys[peak_location]),
                "selected_player_x": float(peak_context["attacker_x"]),
                "selected_player_y": float(peak_context["attacker_y"]),
                "ball_x": float(peak_context["ball_x"]),
                "ball_y": float(peak_context["ball_y"]),
                "ball_distance_m": float(peak_context["attacker_ball_distance_m"]),
                "selected_player_speed_mps": float(peak_context["attacker_speed_mps"]),
                "local_defensive_density_8m": float(peak_context["defenders_within_8m"]),
                "contributing_defender_count": len(contributor_ids),
                "contributing_defender_ids": ",".join(sorted(contributor_ids)),
                "max_teammate_nearest_defender_gain_m": float(np.nanmax(gain_values)) if gain_values else np.nan,
                "mean_teammate_nearest_defender_gain_m": float(np.nanmean(gain_values)) if gain_values else np.nan,
                "mean_teammate_density_5m_reduction": float(np.nanmean(density_values)) if density_values else np.nan,
                "max_passing_lane_openness_gain_m": float(np.nanmax(lane_values)) if lane_values else np.nan,
                "stationary_marking": bool(
                    len(contributors)
                    and contributors["closing_to_player_mps"].abs().fillna(np.inf).lt(0.5).any()
                    and contributors["distance_m"].le(12.0).any()
                ),
                "rapid_closing": bool(
                    len(contributors)
                    and contributors["closing_to_player_mps"].fillna(0.0).gt(1.0).any()
                ),
                "far_side_pin": bool(
                    str(involvement.involvement_state) == "off_ball"
                    and float(peak_context["attacker_ball_distance_m"]) > 25.0
                    and len(contributors) > 0
                ),
                "snapshot_json": _snapshot(
                    attack,
                    defense,
                    before_location,
                    peak_location,
                    attackers,
                    defenders,
                    contributor_ids,
                    affected_ids,
                ),
            }
        )
    return (
        pd.DataFrame(teammate_rows),
        pd.DataFrame(link_rows),
        pd.DataFrame(involvement_rows),
    )


def finalize_space_rows(
    teammates: pd.DataFrame,
    links: pd.DataFrame,
    involvements: pd.DataFrame,
    config: SpaceCreationValidationConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply overlap attribution and produce one model row per involvement."""

    config = config or SpaceCreationValidationConfig()
    teammates = teammates.copy()
    links = links.copy()
    involvements = involvements.copy()
    if links.empty:
        links = pd.DataFrame(
            columns=[
                "involvement_uid",
                "affected_teammate_id",
                "contributing_defender_id",
                "raw_reallocation_score",
            ]
        )
    overlap_keys = [
        "match_id",
        "team",
        "period",
        "peak_frame",
        "contributing_defender_id",
        "affected_teammate_id",
    ]
    if not links.empty:
        links["overlap_attribution_count"] = links.groupby(overlap_keys)[
            "selected_player_id"
        ].transform("nunique")
        links["attributed_reallocation_score"] = (
            links["raw_reallocation_score"] / links["overlap_attribution_count"]
        )
        link_summary = links.groupby(
            ["involvement_uid", "affected_teammate_id"], as_index=False
        ).agg(
            contributing_defender_ids=(
                "contributing_defender_id",
                lambda values: ",".join(sorted(set(map(str, values)))),
            ),
            defender_reallocation_score=("attributed_reallocation_score", "sum"),
            maximum_overlap_attribution=("overlap_attribution_count", "max"),
            contributor_link_count=("contributing_defender_id", "count"),
        )
        link_detail = (
            links.groupby(["involvement_uid", "affected_teammate_id"], sort=False)
            .apply(
                lambda group: json.dumps(
                    [
                        {
                            "defender_id": str(row.contributing_defender_id),
                            "prior_responsibility_type": str(row.prior_responsibility_type),
                            "prior_responsibility_zone": str(row.prior_responsibility_zone),
                            "prior_responsibility_distance_m": round(
                                float(row.prior_responsibility_distance_m), 3
                            ),
                            "overlap_attribution_count": int(
                                row.overlap_attribution_count
                            ),
                            "attributed_reallocation_score": round(
                                float(row.attributed_reallocation_score), 4
                            ),
                        }
                        for row in group.itertuples(index=False)
                    ],
                    separators=(",", ":"),
                ),
                include_groups=False,
            )
            .rename("contributor_link_details")
            .reset_index()
        )
        link_summary = link_summary.merge(
            link_detail,
            on=["involvement_uid", "affected_teammate_id"],
            how="left",
            validate="one_to_one",
        )
        teammates = teammates.merge(
            link_summary,
            left_on=["involvement_uid", "teammate_id"],
            right_on=["involvement_uid", "affected_teammate_id"],
            how="left",
        )
    else:
        teammates["affected_teammate_id"] = pd.NA
        teammates["contributing_defender_ids"] = ""
        teammates["defender_reallocation_score"] = 0.0
        teammates["maximum_overlap_attribution"] = 0
        teammates["contributor_link_count"] = 0
        teammates["contributor_link_details"] = "[]"
    teammates["affected_by_contributing_defender"] = teammates[
        "contributor_link_count"
    ].fillna(0).gt(0)
    teammates["defender_reallocation_score"] = teammates[
        "defender_reallocation_score"
    ].fillna(0.0)
    teammates["contributing_defender_ids"] = teammates[
        "contributing_defender_ids"
    ].fillna("")
    teammates["measurable_space_created"] = [
        measurable_space_created(
            row.nearest_defender_gain_m,
            row.persistent_nearest_defender_gain_m,
            row.density_5m_reduction,
            row.passing_lane_openness_gain_m,
            row.affected_by_contributing_defender,
            config,
        )
        for row in teammates.itertuples(index=False)
    ]
    teammate_summary = teammates.groupby("involvement_uid", as_index=False).agg(
        max_teammate_nearest_defender_gain_m=("nearest_defender_gain_m", "max"),
        mean_teammate_nearest_defender_gain_m=("nearest_defender_gain_m", "mean"),
        mean_teammate_density_5m_reduction=("density_5m_reduction", "mean"),
        max_passing_lane_openness_gain_m=("passing_lane_openness_gain_m", "max"),
        defender_reallocation_score=("defender_reallocation_score", "sum"),
        measurable_teammate_space_created=("measurable_space_created", "any"),
        teammates_with_measurable_space=("measurable_space_created", "sum"),
        space_exploited=("space_exploited", "any"),
        teammate_count=("teammate_id", "nunique"),
    )
    for column in (
        "max_teammate_nearest_defender_gain_m",
        "mean_teammate_nearest_defender_gain_m",
        "mean_teammate_density_5m_reduction",
        "max_passing_lane_openness_gain_m",
    ):
        if column in involvements:
            involvements = involvements.drop(columns=column)
    involvements = involvements.merge(
        teammate_summary, on="involvement_uid", how="left", validate="one_to_one"
    )
    involvements["space_created"] = involvements[
        "measurable_teammate_space_created"
    ].fillna(False)
    involvements["space_exploited"] = (
        involvements["space_created"] & involvements["space_exploited"].fillna(False)
    )
    percentile = involvements.groupby(
        ["match_id", "team", "involvement_state"], dropna=False
    )["mean_raw_gravity"].rank(method="average", pct=True)
    involvements["gravity_percentile_within_context"] = percentile
    involvements["gravity_group"] = np.select(
        [percentile <= 0.25, percentile > 0.75],
        ["bottom", "top"],
        default="middle",
    )
    gravity = involvements["mean_raw_gravity"].astype(float)
    scale = float(gravity.std(ddof=0))
    involvements["gravity_z"] = (gravity - gravity.mean()) / (
        scale if scale > 1e-9 else 1.0
    )
    return teammates, links, involvements


def _cluster_covariance(
    x: np.ndarray,
    residual: np.ndarray,
    clusters: np.ndarray,
    bread: np.ndarray,
) -> np.ndarray:
    codes, unique = pd.factorize(clusters, sort=False)
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for code in range(len(unique)):
        score = x[codes == code].T @ residual[codes == code]
        meat += np.outer(score, score)
    n, k = x.shape
    g = len(unique)
    correction = (g / (g - 1.0)) * ((n - 1.0) / max(n - k, 1.0)) if g > 1 else 1.0
    return correction * bread @ meat @ bread


def _design_matrix(data: pd.DataFrame, controlled: bool) -> tuple[np.ndarray, list[str]]:
    matrix = pd.DataFrame(index=data.index)
    matrix["gravity_z"] = data["gravity_z"].astype(float)
    if controlled:
        numeric = [
            "selected_player_x",
            "selected_player_y",
            "ball_x",
            "ball_y",
            "local_defensive_density_8m",
            "mean_data_confidence",
            "duration_s",
            "team_possession_strength",
        ]
        for column in numeric:
            values = pd.to_numeric(data[column], errors="coerce")
            if column == "duration_s":
                values = np.log1p(np.maximum(values, 0.0))
            scale = float(values.std(ddof=0))
            matrix[column] = (values - values.mean()) / (scale if scale > 1e-9 else 1.0)
        for column in (
            "transition_phase",
            "set_piece",
            "stationary_marking",
            "rapid_closing",
        ):
            matrix[column] = data[column].fillna(False).astype(float)
        matrix["on_ball"] = data["involvement_state"].eq("on_ball").astype(float)
        categories = pd.DataFrame(
            {
                "match_team": data["match_id"].astype(str) + "_" + data["team"].astype(str),
                "position_group": data["position_group"].fillna("Unknown").astype(str),
            },
            index=data.index,
        )
        matrix = pd.concat(
            [matrix, pd.get_dummies(categories, drop_first=True, dtype=float)], axis=1
        )
    matrix = matrix.replace([np.inf, -np.inf], np.nan)
    for column in matrix:
        matrix[column] = matrix[column].fillna(matrix[column].median())
    matrix.insert(0, "intercept", 1.0)
    variable = [
        column
        for column in matrix
        if column == "intercept" or float(matrix[column].std(ddof=0)) > 1e-12
    ]
    return matrix[variable].to_numpy(dtype=float), variable


def _fit_space_model(
    data: pd.DataFrame,
    outcome: str,
    variant: str,
    config: SpaceCreationValidationConfig,
) -> dict[str, Any] | None:
    subset = data.dropna(subset=[outcome, "gravity_z", "possession_key"]).copy()
    if variant == "controlled_open_play":
        subset = subset.loc[~subset["set_piece"]].copy()
    if len(subset) < config.minimum_model_rows:
        return None
    x, names = _design_matrix(subset, controlled=variant != "unadjusted")
    predictor = names.index("gravity_z")
    y = pd.to_numeric(subset[outcome], errors="coerce").to_numpy(dtype=float)
    clusters = subset["possession_key"].astype(str).to_numpy()
    if outcome in BINARY_SPACE_OUTCOMES:
        events = int(y.sum())
        if events < config.minimum_binary_events or len(y) - events < config.minimum_binary_events:
            return None
        model = LogisticRegression(
            C=np.inf, fit_intercept=False, solver="lbfgs", max_iter=1000
        ).fit(x, y.astype(int))
        coefficient = model.coef_.ravel()
        probability = model.predict_proba(x)[:, 1]
        information = x.T @ (x * (probability * (1.0 - probability))[:, None])
        bread = np.linalg.pinv(information)
        covariance = _cluster_covariance(x, y - probability, clusters, bread)
        effect_type = "log_odds"
    else:
        events = None
        coefficient = np.linalg.pinv(x) @ y
        residual = y - x @ coefficient
        bread = np.linalg.pinv(x.T @ x)
        covariance = _cluster_covariance(x, residual, clusters, bread)
        effect_type = "linear"
    effect = float(coefficient[predictor])
    standard_error = float(np.sqrt(max(covariance[predictor, predictor], 0.0)))
    ci_low = effect - 1.96 * standard_error
    ci_high = effect + 1.96 * standard_error
    z_value = effect / standard_error if standard_error > 0 else np.nan
    p_value = math.erfc(abs(z_value) / math.sqrt(2.0)) if np.isfinite(z_value) else np.nan
    return {
        "coefficient": effect,
        "standard_error": standard_error,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "effect_type": effect_type,
        "odds_ratio": math.exp(effect) if effect_type == "log_odds" else np.nan,
        "n": len(subset),
        "event_count": events,
        "possession_cluster_count": int(pd.Series(clusters).nunique()),
    }


def fit_space_models(
    involvements: pd.DataFrame,
    config: SpaceCreationValidationConfig | None = None,
) -> pd.DataFrame:
    """Fit controlled, open-play, FDR, and leave-one-match-out models."""

    config = config or SpaceCreationValidationConfig()
    rows: list[dict[str, Any]] = []
    for outcome in PRIMARY_SPACE_OUTCOMES:
        for variant in ("unadjusted", "controlled", "controlled_open_play"):
            fitted = _fit_space_model(involvements, outcome, variant, config)
            if fitted is not None:
                rows.append(
                    {
                        "outcome": outcome,
                        "model": variant,
                        "held_out_match": pd.NA,
                        **fitted,
                    }
                )
    models = pd.DataFrame(rows)
    primary_mask = models["model"].eq("controlled")
    models["primary_test"] = primary_mask
    models["p_value_adjusted_bh"] = np.nan
    models.loc[primary_mask, "p_value_adjusted_bh"] = benjamini_hochberg(
        models.loc[primary_mask, "p_value"]
    )
    lomo_rows: list[dict[str, Any]] = []
    for match_id in sorted(involvements["match_id"].astype(str).unique()):
        subset = involvements.loc[
            ~involvements["match_id"].astype(str).eq(match_id)
        ].copy()
        gravity = subset["mean_raw_gravity"].astype(float)
        scale = float(gravity.std(ddof=0))
        subset["gravity_z"] = (gravity - gravity.mean()) / (
            scale if scale > 1e-9 else 1.0
        )
        for outcome in PRIMARY_SPACE_OUTCOMES:
            fitted = _fit_space_model(subset, outcome, "controlled", config)
            if fitted is not None:
                lomo_rows.append(
                    {
                        "outcome": outcome,
                        "model": "controlled_leave_one_match_out",
                        "held_out_match": match_id,
                        "primary_test": True,
                        "p_value_adjusted_bh": np.nan,
                        **fitted,
                    }
                )
    return pd.concat([models, pd.DataFrame(lomo_rows)], ignore_index=True, sort=False)


def matched_context_comparison(
    involvements: pd.DataFrame,
    config: SpaceCreationValidationConfig | None = None,
) -> pd.DataFrame:
    """Match top- and bottom-quartile involvements within tactical strata."""

    config = config or SpaceCreationValidationConfig()
    outcomes = [*PRIMARY_SPACE_OUTCOMES, "space_exploited"]
    covariates = [
        "selected_player_x",
        "selected_player_y",
        "ball_x",
        "ball_y",
        "local_defensive_density_8m",
        "mean_data_confidence",
        "duration_s",
        "team_possession_strength",
    ]
    rows: list[dict[str, Any]] = []
    strata = [
        "match_id",
        "team",
        "involvement_state",
        "transition_phase",
        "set_piece",
    ]
    for key, group in involvements.groupby(strata, dropna=False):
        high = group.loc[group["gravity_group"].eq("top")].copy()
        low = group.loc[group["gravity_group"].eq("bottom")].copy()
        if high.empty or low.empty:
            continue
        combined = pd.concat([high, low])
        matrix = pd.DataFrame(index=combined.index)
        for column in covariates:
            values = pd.to_numeric(combined[column], errors="coerce")
            scale = float(values.std(ddof=0))
            matrix[column] = (values - values.mean()) / (scale if scale > 1e-9 else 1.0)
            matrix[column] = matrix[column].fillna(0.0)
        high_matrix = matrix.loc[high.index].to_numpy(dtype=float)
        low_matrix = matrix.loc[low.index].to_numpy(dtype=float)
        for high_location, high_row in enumerate(high.itertuples(index=False)):
            distances = np.sqrt(((low_matrix - high_matrix[high_location]) ** 2).mean(axis=1))
            role_penalty = np.where(
                low["position_group"].fillna("Unknown").astype(str).to_numpy()
                == str(high_row.position_group),
                0.0,
                0.35,
            )
            distances = distances + role_penalty
            low_location = int(np.argmin(distances))
            distance = float(distances[low_location])
            if distance > config.match_caliper:
                continue
            low_row = low.iloc[low_location]
            row: dict[str, Any] = {
                "pair_id": len(rows) + 1,
                "match_id": str(high_row.match_id),
                "team": high_row.team,
                "involvement_state": high_row.involvement_state,
                "transition_phase": bool(high_row.transition_phase),
                "set_piece": bool(high_row.set_piece),
                "high_involvement_uid": high_row.involvement_uid,
                "low_involvement_uid": low_row["involvement_uid"],
                "high_player_id": str(high_row.player_id),
                "low_player_id": str(low_row["player_id"]),
                "match_distance": distance,
                "role_match": str(high_row.position_group) == str(low_row["position_group"]),
                "high_mean_raw_gravity": float(high_row.mean_raw_gravity),
                "low_mean_raw_gravity": float(low_row["mean_raw_gravity"]),
            }
            for outcome in outcomes:
                high_value = float(high_row._asdict()[outcome])
                low_value = float(low_row[outcome])
                row[f"high_{outcome}"] = high_value
                row[f"low_{outcome}"] = low_value
                row[f"difference_{outcome}"] = high_value - low_value
            rows.append(row)
    return pd.DataFrame(rows)


def matched_context_summary(
    matched: pd.DataFrame,
    config: SpaceCreationValidationConfig | None = None,
) -> pd.DataFrame:
    """Return pair-bootstrap intervals for each matched-context outcome."""

    config = config or SpaceCreationValidationConfig()
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(config.random_seed)
    for outcome in (*PRIMARY_SPACE_OUTCOMES, "space_exploited"):
        column = f"difference_{outcome}"
        values = pd.to_numeric(matched.get(column), errors="coerce").dropna().to_numpy()
        if not len(values):
            continue
        indices = rng.integers(0, len(values), size=(config.bootstrap_iterations, len(values)))
        means = values[indices].mean(axis=1)
        rows.append(
            {
                "outcome": outcome,
                "pairs": len(values),
                "mean_high_minus_low": float(values.mean()),
                "bootstrap_ci_low": float(np.quantile(means, 0.025)),
                "bootstrap_ci_high": float(np.quantile(means, 0.975)),
            }
        )
    return pd.DataFrame(rows)


CONVENTIONAL_EVENT_COLUMNS = {
    "carry",
    "end_type",
    "event_type",
    "first_line_break",
    "forward_momentum",
    "frame_end",
    "frame_start",
    "last_line_break",
    "n_opponents_bypassed",
    "pass_distance",
    "pass_outcome",
    "player_id",
    "push_defensive_line",
    "received_in_space",
    "second_last_line_break",
    "team_id",
    "xthreat",
}


def conventional_metrics_from_events(events: pd.DataFrame, match_id: str) -> pd.DataFrame:
    """Aggregate only conventional outputs explicitly available in dynamic events."""

    table = events.copy()
    for column in CONVENTIONAL_EVENT_COLUMNS:
        if column not in table:
            table[column] = np.nan
    table = table.loc[table["player_id"].notna()].copy()
    table["player_id"] = table["player_id"].astype("Int64").astype(str)
    for column in (
        "carry",
        "first_line_break",
        "second_last_line_break",
        "last_line_break",
        "forward_momentum",
        "push_defensive_line",
        "received_in_space",
    ):
        table[column] = _as_bool(table[column])
    end_type = table["end_type"].fillna("").astype(str).str.casefold()
    successful_pass = end_type.eq("pass") & table["pass_outcome"].fillna("").astype(str).str.casefold().eq("successful")
    progressive = successful_pass & (
        table["forward_momentum"]
        | pd.to_numeric(table["n_opponents_bypassed"], errors="coerce").fillna(0).ge(1)
        | pd.to_numeric(table["pass_distance"], errors="coerce").fillna(0).ge(10)
    )
    line_break = successful_pass & table[
        ["first_line_break", "second_last_line_break", "last_line_break"]
    ].any(axis=1)
    table = table.assign(
        shot=end_type.eq("shot"),
        successful_pass=successful_pass,
        progressive_pass_proxy=progressive,
        line_breaking_pass=line_break,
        xthreat_value=pd.to_numeric(table["xthreat"], errors="coerce").fillna(0.0),
    )
    return table.groupby("player_id", as_index=False).agg(
        match_id=("player_id", lambda _: str(match_id)),
        shots=("shot", "sum"),
        successful_passes=("successful_pass", "sum"),
        progressive_passes_proxy=("progressive_pass_proxy", "sum"),
        line_breaking_passes=("line_breaking_pass", "sum"),
        carries=("carry", "sum"),
        passing_options=("event_type", lambda values: values.fillna("").astype(str).str.casefold().eq("passing_option").sum()),
        receptions_in_space=("received_in_space", "sum"),
        defensive_line_pushes=("push_defensive_line", "sum"),
        xthreat_sum_proxy=("xthreat_value", "sum"),
    )


def player_space_summary(
    involvements: pd.DataFrame,
    performances: pd.DataFrame,
    conventional: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build separate Gravity, space-created, space-exploited, and output metrics."""

    performance_summary = performances.groupby("player_id", as_index=False).agg(
        player=("player", "first"),
        position=("position", lambda values: values.mode().iloc[0]),
        position_group=("position_group", lambda values: values.mode().iloc[0]),
        total_minutes=("total_minutes", "sum"),
        eligible_attacking_minutes=("eligible_attacking_minutes", "sum"),
        qualifying_matches=("match_id", "nunique"),
        gravity_per_eligible_attacking_minute=(
            "raw_gravity_per_eligible_attacking_minute",
            lambda values: float(
                np.average(
                    pd.to_numeric(values, errors="coerce").fillna(0.0),
                    weights=performances.loc[values.index, "eligible_attacking_minutes"]
                    .clip(lower=0.0)
                    .fillna(0.0)
                    + 1e-9,
                )
            ),
        ),
    )
    rows: list[dict[str, Any]] = []
    for player_id, group in involvements.groupby("player_id"):
        high = group.loc[group["gravity_group"].eq("top")]
        created = high["space_created"].fillna(False)
        rows.append(
            {
                "player_id": str(player_id),
                "involvement_count": len(group),
                "high_gravity_involvements": len(high),
                "gravity_per_involvement": float(group["raw_gravity_auc"].mean()),
                "mean_raw_gravity": float(group["mean_raw_gravity"].mean()),
                "committed_defenders_at_peak": float(group["contributing_defender_count"].mean()),
                "second_defender_rate": float(group["contributing_defender_count"].ge(2).mean()),
                "defender_reallocation_generated": float(group["defender_reallocation_score"].sum()),
                "teammate_nearest_defender_gain_m": float(group["max_teammate_nearest_defender_gain_m"].mean()),
                "teammate_local_density_reduction": float(group["mean_teammate_density_5m_reduction"].mean()),
                "passing_lane_openness_gained_m": float(group["max_passing_lane_openness_gain_m"].mean()),
                "total_teammate_space_gain_m": float(group["max_teammate_nearest_defender_gain_m"].clip(lower=0).sum()),
                "teammate_space_gain_per_high_gravity_involvement": float(high["max_teammate_nearest_defender_gain_m"].clip(lower=0).mean()) if len(high) else np.nan,
                "pct_high_gravity_involvements_creating_space": float(100.0 * created.mean()) if len(high) else np.nan,
                "pct_created_space_exploited": float(100.0 * high.loc[created, "space_exploited"].mean()) if created.any() else np.nan,
                "stationary_marking_involvement_rate": float(group["stationary_marking"].mean()),
                "far_side_pin_involvement_rate": float(group["far_side_pin"].mean()),
                "data_confidence": float(group["mean_data_confidence"].mean()),
            }
        )
    summary = pd.DataFrame(rows)
    performance_summary["player_id"] = performance_summary["player_id"].astype(str)
    summary = performance_summary.merge(summary, on="player_id", how="inner")
    conventional = conventional.groupby("player_id", as_index=False).sum(numeric_only=True)
    conventional["player_id"] = conventional["player_id"].astype(str)
    comparison = summary.merge(conventional, on="player_id", how="left")
    conventional_columns = [
        "shots",
        "successful_passes",
        "progressive_passes_proxy",
        "line_breaking_passes",
        "carries",
        "receptions_in_space",
        "defensive_line_pushes",
        "xthreat_sum_proxy",
    ]
    for column in conventional_columns:
        comparison[column] = comparison[column].fillna(0.0)
        comparison[f"{column}_per90"] = np.where(
            comparison["total_minutes"] > 0,
            90.0 * comparison[column] / comparison["total_minutes"],
            np.nan,
        )
    comparison["gravity_percentile"] = 100.0 * comparison[
        "gravity_per_involvement"
    ].rank(pct=True)
    comparison["space_creation_percentile"] = 100.0 * comparison[
        "defender_reallocation_generated"
    ].rank(pct=True)
    percentile_columns = []
    for column in conventional_columns:
        target = f"{column}_per90_percentile"
        comparison[target] = 100.0 * comparison[f"{column}_per90"].rank(pct=True)
        percentile_columns.append(target)
    comparison["conventional_output_percentile"] = comparison[
        percentile_columns
    ].mean(axis=1)
    comparison["profile"] = np.select(
        [
            comparison["gravity_percentile"].ge(80) & comparison["conventional_output_percentile"].lt(70),
            comparison["gravity_percentile"].ge(80) & comparison["conventional_output_percentile"].ge(70),
            comparison["gravity_percentile"].lt(50) & comparison["conventional_output_percentile"].ge(80),
        ],
        [
            "possible_under_credited_influence",
            "high_gravity_high_output",
            "ordinary_gravity_high_output",
        ],
        default="other",
    )
    return summary, comparison


def leave_one_match_out_summary(models: pd.DataFrame) -> pd.DataFrame:
    """Summarize coefficient-direction stability across held-out matches."""

    rows: list[dict[str, Any]] = []
    for outcome in PRIMARY_SPACE_OUTCOMES:
        full = models.loc[
            models["outcome"].eq(outcome) & models["model"].eq("controlled")
        ]
        lomo = models.loc[
            models["outcome"].eq(outcome)
            & models["model"].eq("controlled_leave_one_match_out")
        ]
        if full.empty or lomo.empty:
            continue
        full_coefficient = float(full.iloc[0]["coefficient"])
        coefficients = pd.to_numeric(lomo["coefficient"], errors="coerce").dropna()
        same_sign = np.sign(coefficients) == np.sign(full_coefficient)
        rows.append(
            {
                "outcome": outcome,
                "full_controlled_coefficient": full_coefficient,
                "leave_one_match_out_runs": len(coefficients),
                "sign_stability": float(same_sign.mean()) if len(coefficients) else np.nan,
                "minimum_coefficient": float(coefficients.min()) if len(coefficients) else np.nan,
                "maximum_coefficient": float(coefficients.max()) if len(coefficients) else np.nan,
                "most_influential_held_out_match": (
                    str(
                        lomo.loc[
                            (lomo["coefficient"] - full_coefficient).abs().idxmax(),
                            "held_out_match",
                        ]
                    )
                    if len(coefficients)
                    else ""
                ),
            }
        )
    return pd.DataFrame(rows)


def primary_result_table(
    models: pd.DataFrame, matched_summary: pd.DataFrame
) -> pd.DataFrame:
    """Place controlled, open-play, matched, and LOMO evidence side by side."""

    controlled = models.loc[models["model"].eq("controlled")].copy()
    keep = [
        "outcome",
        "coefficient",
        "ci_low",
        "ci_high",
        "p_value",
        "p_value_adjusted_bh",
        "n",
        "event_count",
        "possession_cluster_count",
    ]
    controlled = controlled[keep].rename(
        columns={
            "coefficient": "controlled_coefficient",
            "ci_low": "controlled_ci_low",
            "ci_high": "controlled_ci_high",
            "n": "controlled_n",
        }
    )
    open_play = models.loc[models["model"].eq("controlled_open_play")].copy()
    open_play = open_play[
        ["outcome", "coefficient", "ci_low", "ci_high", "n", "event_count"]
    ].rename(
        columns={
            "coefficient": "open_play_coefficient",
            "ci_low": "open_play_ci_low",
            "ci_high": "open_play_ci_high",
            "n": "open_play_n",
            "event_count": "open_play_event_count",
        }
    )
    lomo = leave_one_match_out_summary(models)
    matched = matched_summary.rename(
        columns={
            "pairs": "matched_pairs",
            "mean_high_minus_low": "matched_high_minus_low",
            "bootstrap_ci_low": "matched_ci_low",
            "bootstrap_ci_high": "matched_ci_high",
        }
    )
    result = controlled.merge(open_play, on="outcome", how="outer")
    result = result.merge(lomo, on="outcome", how="left")
    result = result.merge(matched, on="outcome", how="left")
    return result


def classify_space_evidence(
    primary: pd.DataFrame,
    involvements: pd.DataFrame,
    config: SpaceCreationValidationConfig | None = None,
) -> str:
    """Apply a conservative, pre-declared evidence classification."""

    config = config or SpaceCreationValidationConfig()
    if (
        len(involvements) < config.minimum_model_rows
        or involvements["match_id"].astype(str).nunique() < 8
        or primary["controlled_coefficient"].notna().sum() < 3
    ):
        return "insufficient_sample"
    table = primary.copy()
    table["controlled_positive_fdr"] = (
        table["controlled_coefficient"].gt(0)
        & table["p_value_adjusted_bh"].lt(0.05)
        & table["controlled_ci_low"].gt(0)
    )
    table["open_play_positive"] = table["open_play_coefficient"].gt(0)
    table["lomo_stable"] = table["sign_stability"].ge(0.8)
    table["matched_positive"] = table["matched_ci_low"].gt(0)
    table["robust_positive"] = (
        table["controlled_positive_fdr"]
        & table["open_play_positive"]
        & table["lomo_stable"]
    )
    independent = table["outcome"].isin(
        {
            "max_teammate_nearest_defender_gain_m",
            "mean_teammate_density_5m_reduction",
            "max_passing_lane_openness_gain_m",
        }
    )
    if (
        int(table["robust_positive"].sum()) >= 3
        and int((table["robust_positive"] & independent).sum()) >= 2
        and int(table["matched_positive"].sum()) >= 2
    ):
        return "provisional_support"
    if not table["controlled_positive_fdr"].any() and not table["matched_positive"].any():
        return "null"
    return "mixed"


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def _markdown_table(table: pd.DataFrame, columns: list[str]) -> list[str]:
    if table.empty:
        return ["No estimable results."]
    rows = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in table[columns].itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(_fmt(value))
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return rows


def write_case_studies(
    comparison: pd.DataFrame,
    involvements: pd.DataFrame,
    output_path: str | Path,
) -> pd.DataFrame:
    """Select four deterministic player archetypes without narrative cherry-picking."""

    profiles = [
        ("High Gravity, modest conventional output", 90.0, 50.0),
        ("High Gravity, high conventional output", 90.0, 90.0),
        ("Lower Gravity, high conventional output", 30.0, 90.0),
        ("Average Gravity and conventional output", 50.0, 50.0),
    ]
    available = comparison.copy()
    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    for label, gravity_target, output_target in profiles:
        candidates = available.loc[~available["player_id"].astype(str).isin(used)].copy()
        if candidates.empty:
            break
        candidates["selection_distance"] = np.hypot(
            candidates["gravity_percentile"] - gravity_target,
            candidates["conventional_output_percentile"] - output_target,
        )
        player = candidates.sort_values(
            ["selection_distance", "eligible_attacking_minutes"],
            ascending=[True, False],
        ).iloc[0]
        player_id = str(player["player_id"])
        used.add(player_id)
        moments = involvements.loc[involvements["player_id"].astype(str).eq(player_id)]
        moment = moments.sort_values(
            ["defender_reallocation_score", "mean_raw_gravity"], ascending=False
        ).iloc[0]
        chosen.append(
            {
                "archetype": label,
                "player_id": player_id,
                "player": player["player"],
                "position_group": player["position_group"],
                "gravity_percentile": float(player["gravity_percentile"]),
                "conventional_output_percentile": float(
                    player["conventional_output_percentile"]
                ),
                "space_creation_percentile": float(player["space_creation_percentile"]),
                "involvement_uid": moment["involvement_uid"],
                "involvement_state": moment["involvement_state"],
                "mean_raw_gravity": float(moment["mean_raw_gravity"]),
                "defender_reallocation_score": float(
                    moment["defender_reallocation_score"]
                ),
                "max_teammate_nearest_defender_gain_m": float(
                    moment["max_teammate_nearest_defender_gain_m"]
                ),
                "space_created": bool(moment["space_created"]),
                "space_exploited": bool(moment["space_exploited"]),
                "eligible_attacking_minutes": float(player["eligible_attacking_minutes"]),
            }
        )
    selected = pd.DataFrame(chosen)
    lines = [
        "# Football Gravity player case studies",
        "",
        "These cases were selected mechanically by distance to four pre-declared Gravity/output percentile profiles. They are descriptive, not causal player evaluations.",
        "",
    ]
    for row in selected.itertuples(index=False):
        lines.extend(
            [
                f"## {row.archetype}: {row.player}",
                "",
                f"- Role: {row.position_group}; eligible attacking minutes: {_fmt(row.eligible_attacking_minutes, 1)}.",
                f"- Sample percentiles: Gravity {_fmt(row.gravity_percentile, 1)}, space-creation {_fmt(row.space_creation_percentile, 1)}, supported conventional output {_fmt(row.conventional_output_percentile, 1)}.",
                f"- Representative involvement `{row.involvement_uid}` was {row.involvement_state}: mean Raw Gravity {_fmt(row.mean_raw_gravity)}, reallocation score {_fmt(row.defender_reallocation_score)}, maximum teammate nearest-defender gain {_fmt(row.max_teammate_nearest_defender_gain_m)} m.",
                f"- Space created: {row.space_created}; subsequently exploited within the tracking/event proxy window: {row.space_exploited}.",
                "- Interpretation limit: the profile is relative only to this 10-match SkillCorner sample and may reflect role, team style, opponent, or tracking coverage.",
                "",
            ]
        )
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    return selected


def _plot_space_moment(
    row: pd.Series,
    teammate_rows: pd.DataFrame,
    link_rows: pd.DataFrame,
    output_path: Path,
    category: str,
) -> None:
    snapshot = json.loads(row["snapshot_json"])
    fig, axis = plt.subplots(figsize=(9.2, 6.1))
    axis.set_xlim(0, 105)
    axis.set_ylim(0, 68)
    axis.set_aspect("equal")
    axis.set_facecolor("#1d6b3c")
    axis.plot([0, 105, 105, 0, 0], [0, 0, 68, 68, 0], color="white", lw=1.2)
    axis.plot([52.5, 52.5], [0, 68], color="white", lw=0.8, alpha=0.7)
    axis.add_patch(plt.Circle((52.5, 34), 9.15, fill=False, color="white", lw=0.8, alpha=0.7))
    axis.plot([88.5, 105, 105, 88.5, 88.5], [13.84, 13.84, 54.16, 54.16, 13.84], color="white", lw=0.8)

    selected_id = str(row["player_id"])
    contributors = set(map(str, snapshot.get("contributors", [])))
    affected = set(map(str, snapshot.get("affected_teammates", [])))
    before_by_type: dict[str, dict[str, tuple[float, float]]] = {}
    peak_by_type: dict[str, dict[str, tuple[float, float]]] = {}
    for kind in ("attackers", "defenders"):
        before_by_type[kind] = {
            str(point["id"]): (float(point["x"]), float(point["y"]))
            for point in snapshot["before"][kind]
        }
        peak_by_type[kind] = {
            str(point["id"]): (float(point["x"]), float(point["y"]))
            for point in snapshot["peak"][kind]
        }

    for player, point in peak_by_type["attackers"].items():
        color = "#ffd54f" if player == selected_id else "#55c8ff" if player in affected else "#d9f2ff"
        size = 130 if player == selected_id else 92
        axis.scatter(*point, s=size, c=color, edgecolor="#111111", zorder=6)
        before = before_by_type["attackers"].get(player)
        if before and player in affected:
            axis.annotate(
                "",
                xy=point,
                xytext=before,
                arrowprops={"arrowstyle": "->", "color": "#55c8ff", "lw": 1.6},
                zorder=6,
            )
            axis.scatter(*before, marker="x", s=55, c="#55c8ff", zorder=7)
        if player == selected_id:
            for radius in (3, 5, 8, 12):
                axis.add_patch(plt.Circle(point, radius, fill=False, color="#ffd54f", alpha=0.22, lw=0.8))
    for defender, point in peak_by_type["defenders"].items():
        color = "#ff5252" if defender in contributors else "#f3a6a6"
        axis.scatter(*point, marker="s", s=85, c=color, edgecolor="#111111", zorder=5)
        before = before_by_type["defenders"].get(defender)
        if before and defender in contributors:
            axis.annotate(
                "",
                xy=point,
                xytext=before,
                arrowprops={"arrowstyle": "->", "color": "#ffeb3b", "lw": 2.0},
                zorder=7,
            )
            axis.scatter(*before, marker="x", s=70, c="#ffeb3b", zorder=7)
    ball_before = tuple(snapshot["before"]["ball"])
    ball_peak = tuple(snapshot["peak"]["ball"])
    axis.scatter(*ball_peak, s=55, c="white", edgecolor="black", zorder=8)
    axis.annotate(
        "",
        xy=ball_peak,
        xytext=ball_before,
        arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.4},
    )

    affected_rows = teammate_rows.loc[
        teammate_rows["involvement_uid"].eq(row["involvement_uid"])
        & teammate_rows["affected_by_contributing_defender"].fillna(False)
    ]
    if not affected_rows.empty:
        best = affected_rows.sort_values("nearest_defender_gain_m", ascending=False).iloc[0]
        axis.text(
            1.5,
            2.0,
            f"Affected teammate {best['teammate_id']}: nearest defender {best['nearest_defender_before_m']:.2f}→{best['nearest_defender_peak_m']:.2f} m; density5 {int(best['density_5m_before'])}→{int(best['density_5m_peak'])}",
            color="white",
            fontsize=8.5,
            bbox={"facecolor": "#10251a", "alpha": 0.82, "edgecolor": "none"},
        )
    detail = link_rows.loc[link_rows["involvement_uid"].eq(row["involvement_uid"])]
    responsibility = ", ".join(
        f"D{value.contributing_defender_id}←{value.prior_responsibility_type}:{value.prior_responsibility_zone}"
        for value in detail.head(3).itertuples(index=False)
    ) or "no material defender linkage"
    axis.set_title(
        f"{category} | {row['player']} | {row['involvement_state']} | Gravity {row['mean_raw_gravity']:.3f}\n"
        f"Reallocation {row['defender_reallocation_score']:.3f}; created={bool(row['space_created'])}; exploited={bool(row['space_exploited'])} | {responsibility}",
        fontsize=10,
    )
    axis.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#ffd54f", markeredgecolor="#111", markersize=9, label="Selected attacker"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#55c8ff", markeredgecolor="#111", markersize=8, label="Affected teammate"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#d9f2ff", markeredgecolor="#111", markersize=8, label="Other teammate"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor="#ff5252", markeredgecolor="#111", markersize=8, label="Contributing defender"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor="#f3a6a6", markeredgecolor="#111", markersize=8, label="Other defender"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#111", markersize=6, label="Ball"),
        ],
        loc="lower right",
        ncol=2,
        fontsize=7,
        framealpha=0.82,
    )
    axis.set_xticks([])
    axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(output_path, dpi=115, bbox_inches="tight")
    plt.close(fig)


def export_visual_validation(
    involvements: pd.DataFrame,
    teammates: pd.DataFrame,
    links: pd.DataFrame,
    matched: pd.DataFrame,
    output_dir: str | Path,
) -> pd.DataFrame:
    """Export auditable high/no-gain/low and special-case pitch snapshots."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    top = involvements.loc[involvements["gravity_group"].eq("top")]
    selections: list[tuple[str, pd.DataFrame, int]] = [
        (
            "high_large_gain",
            top.loc[top["space_created"]].sort_values(
                ["max_teammate_nearest_defender_gain_m", "mean_raw_gravity"],
                ascending=False,
            ),
            20,
        ),
        (
            "high_no_measurable_gain",
            top.loc[~top["space_created"]].sort_values("mean_raw_gravity", ascending=False),
            20,
        ),
    ]
    low_ids = matched.get("low_involvement_uid", pd.Series(dtype=str)).drop_duplicates().head(20)
    selections.append(
        (
            "low_matched_control",
            involvements.loc[involvements["involvement_uid"].isin(low_ids)],
            20,
        )
    )
    selections.extend(
        [
            ("stationary_off_ball_pin", involvements.loc[involvements["stationary_marking"] & involvements["involvement_state"].eq("off_ball")].sort_values("mean_raw_gravity", ascending=False), 5),
            ("far_side_pin", involvements.loc[involvements["far_side_pin"]].sort_values("mean_raw_gravity", ascending=False), 5),
            ("defender_reallocation", involvements.sort_values("defender_reallocation_score", ascending=False), 5),
            ("created_not_exploited", involvements.loc[involvements["space_created"] & ~involvements["space_exploited"]].sort_values("mean_raw_gravity", ascending=False), 5),
            ("created_and_exploited", involvements.loc[involvements["space_exploited"]].sort_values("mean_raw_gravity", ascending=False), 5),
        ]
    )
    manifest: list[dict[str, Any]] = []
    for category, candidates, limit in selections:
        for index, (_, row) in enumerate(candidates.head(limit).iterrows(), start=1):
            token = zlib.crc32(str(row["involvement_uid"]).encode("utf-8")) & 0xFFFFFFFF
            filename = f"{category}_{index:02d}_{token:08x}.png"
            _plot_space_moment(row, teammates, links, destination / filename, category)
            manifest.append(
                {
                    "category": category,
                    "involvement_uid": row["involvement_uid"],
                    "file": f"visuals/{filename}",
                    "mean_raw_gravity": row["mean_raw_gravity"],
                    "max_teammate_nearest_defender_gain_m": row["max_teammate_nearest_defender_gain_m"],
                    "space_created": row["space_created"],
                    "space_exploited": row["space_exploited"],
                }
            )
    result = pd.DataFrame(manifest)
    result.to_csv(destination.parent / "visual_manifest.csv", index=False)
    return result


def write_space_creation_report(
    output_path: str | Path,
    classification: str,
    involvements: pd.DataFrame,
    teammates: pd.DataFrame,
    primary: pd.DataFrame,
    matched_summary: pd.DataFrame,
    comparison: pd.DataFrame,
    cases: pd.DataFrame,
    visual_manifest: pd.DataFrame,
    performance_count: int,
) -> None:
    """Write the evidence checkpoint report without modifying public claims."""

    top = involvements.loc[involvements["gravity_group"].eq("top")]
    bottom = involvements.loc[involvements["gravity_group"].eq("bottom")]
    false_positive = top.loc[~top["space_created"]].sort_values("mean_raw_gravity", ascending=False)
    false_negative = bottom.loc[bottom["space_created"]].sort_values(
        "max_teammate_nearest_defender_gain_m", ascending=False
    )
    conventional_per90 = [
        column
        for column in comparison.columns
        if column.endswith("_per90") and column != "gravity_per_eligible_attacking_minute"
    ]
    correlation_rows = []
    for metric in conventional_per90:
        correlation_rows.append(
            {
                "metric": metric,
                "Gravity correlation": comparison["gravity_per_involvement"].corr(comparison[metric]),
                "reallocation correlation": comparison["defender_reallocation_generated"].corr(comparison[metric]),
            }
        )
    correlations = pd.DataFrame(correlation_rows)
    compact_primary = primary.copy()
    compact_primary["outcome"] = compact_primary["outcome"].map(OUTCOME_LABELS).fillna(compact_primary["outcome"])
    lines = [
        "# Football Gravity: defensive resource consumption and teammate-space validation",
        "",
        f"**Evidence classification: `{classification}`**",
        "",
        "## Exact hypothesis",
        "",
        "Higher player-specific Raw Gravity is associated with defenders abandoning other responsibilities, increasing usable space or reducing defensive pressure for the selected player's teammates. Space creation is measured separately from whether the team later exploits it. This is an associational test, not causal identification.",
        "",
        "The existing Raw Gravity formula was not changed for this experiment.",
        "",
        "## Sample",
        "",
        f"- Matches: {involvements['match_id'].astype(str).nunique()} SkillCorner Open Data matches.",
        f"- Qualifying player-match performances: {performance_count}.",
        f"- Unique players: {involvements['player_id'].astype(str).nunique()}.",
        f"- Unique Gravity involvements with auditable before/after geometry: {len(involvements):,}.",
        f"- Possession clusters: {involvements['possession_key'].nunique():,}.",
        f"- Teammate-involvement observations: {len(teammates):,}.",
        f"- Open-play involvements: {(~involvements['set_piece']).sum():,}; set-play involvements: {involvements['set_piece'].sum():,}.",
        "",
        "## Construction and timestamp boundaries",
        "",
        "For each eligible involvement, teammate geometry is compared from one second before the Gravity peak to the peak and one second after it. A contributing defender's prior responsibility is assessed 0.5 seconds before the peak. Exploitation is checked after the peak through three seconds. Predictor construction ends at the Gravity peak; subsequent positions are outcomes only. Nearest- and second-nearest-defender distance, density within 3/5/8 m, a transparent exponential pressure proxy, defensive-centroid distance, passing-lane obstruction distance, goal-side defenders, and open space toward goal are retained separately.",
        "",
        "A defender is linked to the nearest prior teammate when within 12 m; otherwise the prior responsibility is labelled as a zone. Overlapping attribution at the same match/team/period/peak/defender/affected-teammate is divided by the number of selected attackers receiving that attribution and is explicitly recorded. Voronoi area was not used because intermittent broadcast-derived player visibility makes frame-to-frame polygons unstable.",
        "",
        "## Primary controlled results",
        "",
        "Coefficients represent a one-standard-deviation increase in Raw Gravity. Linear outcomes retain their native units; the binary outcome is in log-odds. Benjamini–Hochberg adjustment covers the five pre-declared primary teammate-space outcomes.",
        "",
    ]
    lines.extend(
        _markdown_table(
            compact_primary,
            [
                "outcome",
                "controlled_coefficient",
                "controlled_ci_low",
                "controlled_ci_high",
                "p_value_adjusted_bh",
                "open_play_coefficient",
                "matched_high_minus_low",
                "matched_ci_low",
                "matched_ci_high",
                "sign_stability",
            ],
        )
    )
    lines.extend(
        [
            "",
            "Controls include role, player and ball location, on/off-ball state, transition state, team possession share, local density, set play, match-team, data confidence, involvement duration, stationary marking, and rapid closing. Standard errors are possession-cluster robust. Open-play-only models remove set plays; leave-one-match-out refits repeat the controlled model after removing each match.",
            "",
            "## Descriptive and matched-context results",
            "",
            f"Top-quartile involvements created measurable attributed teammate space in {100.0 * top['space_created'].mean():.1f}% of cases versus {100.0 * bottom['space_created'].mean():.1f}% for bottom-quartile involvements. Created space was subsequently exploited within the available three-second tracking/event proxy in {100.0 * involvements.loc[involvements['space_created'], 'space_exploited'].mean():.1f}% of created-space cases.",
            "",
        ]
    )
    matched_display = matched_summary.copy()
    matched_display["outcome"] = matched_display["outcome"].map(OUTCOME_LABELS).fillna(matched_display["outcome"])
    lines.extend(
        _markdown_table(
            matched_display,
            ["outcome", "pairs", "mean_high_minus_low", "bootstrap_ci_low", "bootstrap_ci_high"],
        )
    )
    lines.extend(
        [
            "",
            "Matching is within the same match, team, on/off-ball state, transition state, and set-play state, then nearest-neighbour matched on player/ball location, local density, confidence, duration, team possession share, and role. Matching is with replacement and does not establish causality.",
            "",
            "## Conventional-output comparison",
            "",
            "Only event-supported measures are used: shots, successful passes, progressive-pass proxy, line-breaking passes, carries, receptions in space, defensive-line pushes, and xThreat proxy. Goals, assists, xG, xA, dribbles, and final-third touches are not claimed because they are not reliably supported by this event extract.",
            "",
        ]
    )
    if not correlations.empty:
        lines.extend(_markdown_table(correlations, list(correlations.columns)))
    lines.extend(
        [
            "",
            "## Stationary marking, far-side pinning, and failure modes",
            "",
            f"- Stationary-marking involvements: {int(involvements['stationary_marking'].sum()):,}; stationary off-ball: {int((involvements['stationary_marking'] & involvements['involvement_state'].eq('off_ball')).sum()):,}.",
            f"- Far-side off-ball pin proxy: {int(involvements['far_side_pin'].sum()):,} involvements.",
            f"- High-Gravity/no-measurable-space cases (false-positive audit set, not proven errors): {len(false_positive):,}.",
            f"- Low-Gravity/measurable-space cases (false-negative audit set, not proven errors): {len(false_negative):,}.",
            f"- Visuals exported: {len(visual_manifest):,}; categories and exact involvement IDs are in `visual_manifest.csv`.",
            "",
            "Likely false positives include congested situations in which a defender is already close but no teammate's observable pressure falls, plus attribution events where the same tactical shift benefits several attackers. Likely false negatives include stationary pins, zonal occupation, and lane manipulation without a large nearest-defender change. Broadcast extrapolation and missing off-screen players can affect both. The binary attributed outcome and reallocation score partially reuse contributor identification from Gravity, so independent geometric outcomes (nearest-defender distance, density, and lane openness) carry more validation weight.",
            "",
            "## Case studies",
            "",
            "Four mechanically selected archetypes are documented in `case_studies.md`; they were not chosen to produce a desired story.",
            "",
        ]
    )
    if not cases.empty:
        lines.extend(
            _markdown_table(
                cases,
                [
                    "archetype",
                    "player",
                    "gravity_percentile",
                    "conventional_output_percentile",
                    "space_creation_percentile",
                    "involvement_uid",
                ],
            )
        )
    lines.extend(
        [
            "",
            "## Earlier immediate-outcome diagnostic",
            "",
            "The earlier predictive-value experiment remains a separate diagnostic: higher Gravity was associated with lower immediate progression and pitch-value outcomes in this sample. That may be consistent with Gravity identifying difficult, congested situations, but it is not proof of hidden value and was not removed or tuned away.",
            "",
            "## Interpretation and résumé-claim boundary",
            "",
            f"The final classification is `{classification}`. This experiment supports describing the project as an interpretable tracking-data research prototype tested on 10 professional matches, with defender-level attribution, teammate-space outcomes, matched-context comparisons, cluster-robust controlled models, open-play checks, FDR correction, leave-one-match-out analysis, and visual audit material.",
            "",
        ]
    )
    if classification == "provisional_support":
        lines.append("A narrowly supported result claim is: *Within this 10-match sample, higher Football Gravity was provisionally associated with several measures of teammate-space creation after contextual controls and robustness checks.* Do not generalize beyond this sample or claim causality, player quality, market undervaluation, commercial readiness, or out-of-sample prediction.")
    elif classification == "mixed":
        lines.append("The evidence is mixed. Résumé and public claims should describe the experiment and engineering/validation scope, not claim that Gravity has established hidden value or consistent teammate-space creation.")
    elif classification == "null":
        lines.append("No measurable teammate-space relationship was established. Résumé and public claims should describe the prototype and transparent null-result validation only.")
    else:
        lines.append("The available sample was insufficient for the planned test. No empirical teammate-space claim is supported.")
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def finalize_space_creation_outputs(
    output_dir: str | Path,
    performance_count: int,
) -> dict[str, Any]:
    """Generate visuals and the report from compact, already-written results."""

    destination = Path(output_dir)
    involvements = pd.read_csv(destination / "involvement_space_outcomes.csv")
    for column in (
        "transition_phase",
        "set_piece",
        "stationary_marking",
        "rapid_closing",
        "far_side_pin",
        "space_created",
        "space_exploited",
    ):
        involvements[column] = _as_bool(involvements[column])
    teammate_columns = {
        "involvement_uid",
        "teammate_id",
        "affected_by_contributing_defender",
        "nearest_defender_before_m",
        "nearest_defender_peak_m",
        "nearest_defender_gain_m",
        "density_5m_before",
        "density_5m_peak",
    }
    teammates = pd.read_csv(
        destination / "teammate_space_events.csv",
        usecols=lambda column: column in teammate_columns,
    )
    teammates["affected_by_contributing_defender"] = _as_bool(
        teammates["affected_by_contributing_defender"]
    )
    link_columns = {
        "involvement_uid",
        "contributing_defender_id",
        "prior_responsibility_type",
        "prior_responsibility_zone",
    }
    links = pd.read_csv(
        destination / "defender_attribution_links.csv",
        usecols=lambda column: column in link_columns,
    )
    matched = pd.read_csv(destination / "matched_context_results.csv")
    matched_summary = pd.read_csv(destination / "matched_context_summary.csv")
    primary = pd.read_csv(destination / "primary_results.csv")
    comparison = pd.read_csv(destination / "conventional_metric_comparison.csv")
    classification = classify_space_evidence(primary, involvements)
    cases = write_case_studies(
        comparison, involvements, destination / "case_studies.md"
    )
    visual_manifest = export_visual_validation(
        involvements,
        teammates,
        links,
        matched,
        destination / "visuals",
    )
    write_space_creation_report(
        destination / "space_creation_report.md",
        classification,
        involvements,
        teammates,
        primary,
        matched_summary,
        comparison,
        cases,
        visual_manifest,
        performance_count=performance_count,
    )
    summary = {
        "classification": classification,
        "matches": int(involvements["match_id"].astype(str).nunique()),
        "qualifying_player_match_performances": int(performance_count),
        "unique_players": int(involvements["player_id"].astype(str).nunique()),
        "unique_involvements": int(len(involvements)),
        "possession_clusters": int(involvements["possession_key"].nunique()),
        "teammate_observations": int(len(pd.read_csv(destination / "teammate_space_events.csv", usecols=["involvement_uid"]))),
        "visuals": int(len(visual_manifest)),
        "output": str(destination.resolve()),
    }
    (destination / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _read_events(path: Path) -> pd.DataFrame:
    requested = set(CONVENTIONAL_EVENT_COLUMNS) | {"period"}
    return pd.read_csv(path, usecols=lambda column: column in requested, low_memory=False)


def run_space_creation_experiment(
    data_root: str | Path,
    performances_path: str | Path,
    output_dir: str | Path,
    config: SpaceCreationValidationConfig | None = None,
) -> dict[str, Any]:
    """Run the full 10-match teammate-space validation with resumable caches."""

    config = config or SpaceCreationValidationConfig()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    cache = destination / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    performances = pd.read_csv(performances_path)
    for column in ("match_id", "player_id"):
        performances[column] = performances[column].astype(str)
    adapter = SkillCornerAdapter(data_root)
    all_teammates: list[pd.DataFrame] = []
    all_links: list[pd.DataFrame] = []
    all_involvements: list[pd.DataFrame] = []
    conventional_rows: list[pd.DataFrame] = []
    completed = 0
    total = len(performances)
    for match_id, match_performances in performances.groupby("match_id", sort=True):
        print(f"Loading match {match_id} ({len(match_performances)} qualifying player performances)...", flush=True)
        match_cache_complete = all(
            all(
                (cache / f"{match_id}_{row.team}_{row.player_id}_{suffix}.csv").exists()
                for suffix in ("teammates", "links", "involvements")
            )
            for row in match_performances.itertuples(index=False)
        )
        if match_cache_complete:
            match_directory = adapter._match_directory(str(match_id))
            events = _read_events(match_directory / f"{match_id}_dynamic_events.csv")
            conventional_rows.append(conventional_metrics_from_events(events, str(match_id)))
            for performance in match_performances.itertuples(index=False):
                prefix = cache / f"{match_id}_{performance.team}_{performance.player_id}"
                teammate_table = pd.read_csv(prefix.with_name(prefix.name + "_teammates.csv"))
                link_table = pd.read_csv(prefix.with_name(prefix.name + "_links.csv"))
                involvement_table = pd.read_csv(prefix.with_name(prefix.name + "_involvements.csv"))
                for column in (
                    "transition_phase",
                    "set_piece",
                    "stationary_marking",
                    "rapid_closing",
                    "far_side_pin",
                ):
                    involvement_table[column] = _as_bool(involvement_table[column])
                all_teammates.append(teammate_table)
                all_links.append(link_table)
                all_involvements.append(involvement_table)
                completed += 1
            print(f"Read {completed}/{total} completed player caches", flush=True)
            continue
        provider_match = adapter.load_match(str(match_id))
        match_directory = provider_match.source_paths["metadata"].parent
        phases = pd.read_csv(match_directory / f"{match_id}_phases_of_play.csv")
        events = _read_events(match_directory / f"{match_id}_dynamic_events.csv")
        conventional_rows.append(conventional_metrics_from_events(events, str(match_id)))
        for team, team_performances in match_performances.groupby("team", sort=True):
            oriented = provider_match.to_tracking_match(str(team))
            for performance in team_performances.itertuples(index=False):
                player_id = str(performance.player_id)
                prefix = cache / f"{match_id}_{team}_{player_id}"
                teammate_cache = prefix.with_name(prefix.name + "_teammates.csv")
                link_cache = prefix.with_name(prefix.name + "_links.csv")
                involvement_cache = prefix.with_name(prefix.name + "_involvements.csv")
                if teammate_cache.exists() and link_cache.exists() and involvement_cache.exists():
                    teammate_table = pd.read_csv(teammate_cache)
                    link_table = pd.read_csv(link_cache)
                    involvement_table = pd.read_csv(involvement_cache)
                    for column in (
                        "transition_phase",
                        "set_piece",
                        "stationary_marking",
                        "rapid_closing",
                        "far_side_pin",
                    ):
                        involvement_table[column] = _as_bool(involvement_table[column])
                else:
                    teammate_table, link_table, involvement_table = _process_player(
                        oriented,
                        str(team),
                        player_id,
                        str(performance.player),
                        str(performance.position),
                        str(performance.position_group),
                        phases,
                        events,
                        config,
                    )
                    teammate_table.to_csv(teammate_cache, index=False)
                    link_table.to_csv(link_cache, index=False)
                    involvement_table.to_csv(involvement_cache, index=False)
                all_teammates.append(teammate_table)
                all_links.append(link_table)
                all_involvements.append(involvement_table)
                completed += 1
                if completed % 5 == 0 or completed == total:
                    print(f"Processed {completed}/{total} player performances", flush=True)
            del oriented
        del provider_match
    teammates, links, involvements = finalize_space_rows(
        pd.concat(all_teammates, ignore_index=True),
        pd.concat(all_links, ignore_index=True),
        pd.concat(all_involvements, ignore_index=True),
        config,
    )
    context_columns = [
        "involvement_uid",
        "player_id",
        "player",
        "position",
        "involvement_state",
        "mean_raw_gravity",
        "peak_raw_gravity",
        "mean_data_confidence",
        "phase_type",
        "transition_phase",
        "set_piece",
        "gravity_group",
        "gravity_percentile_within_context",
        "possession_key",
    ]
    teammates = teammates.merge(
        involvements[context_columns],
        on="involvement_uid",
        how="left",
        validate="many_to_one",
    )
    conventional = pd.concat(conventional_rows, ignore_index=True)
    models = fit_space_models(involvements, config)
    matched = matched_context_comparison(involvements, config)
    matched_summary = matched_context_summary(matched, config)
    player_summary, comparison = player_space_summary(
        involvements, performances, conventional
    )
    primary = primary_result_table(models, matched_summary)
    classification = classify_space_evidence(primary, involvements, config)

    teammates.to_csv(destination / "teammate_space_events.csv", index=False)
    links.to_csv(destination / "defender_attribution_links.csv", index=False)
    involvements.to_csv(destination / "involvement_space_outcomes.csv", index=False)
    player_summary.to_csv(destination / "player_space_summary.csv", index=False)
    comparison.to_csv(destination / "conventional_metric_comparison.csv", index=False)
    matched.to_csv(destination / "matched_context_results.csv", index=False)
    matched_summary.to_csv(destination / "matched_context_summary.csv", index=False)
    models.to_csv(destination / "model_coefficients.csv", index=False)
    primary.to_csv(destination / "primary_results.csv", index=False)
    del teammates, links, involvements, conventional, models, matched
    del matched_summary, player_summary, comparison, primary
    gc.collect()
    return finalize_space_creation_outputs(destination, len(performances))
