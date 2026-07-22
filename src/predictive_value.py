"""Leakage-safe predictive-value experiment for Football Gravity involvements."""

from __future__ import annotations

import math
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .adapters import SkillCornerAdapter


BINARY_OUTCOMES = {
    "attacking_third_entry",
    "penalty_area_entry",
    "line_breaking_pass",
    "possession_retained",
    "progressive_pass_proxy",
    "shot",
    "teammate_received_in_space",
}

CONTINUOUS_OUTCOMES = {
    "ball_progression_m",
    "maximum_ball_progression_m",
    "defensive_compactness_change_m",
    "pitch_value_change_proxy",
    "successful_pass_target_xthreat_proxy",
    "teammate_separation_gain_proxy_m",
}

OUTCOME_LABELS = {
    "attacking_third_entry": "Attacking-third entry",
    "ball_progression_m": "Net ball progression (m)",
    "defensive_compactness_change_m": "Defensive compactness change (m, proxy)",
    "line_breaking_pass": "Successful line-breaking pass",
    "maximum_ball_progression_m": "Maximum forward ball progression (m)",
    "penalty_area_entry": "Penalty-area entry",
    "pitch_value_change_proxy": "Simple pitch-value change (proxy)",
    "possession_retained": "Possession retained through horizon",
    "progressive_pass_proxy": "Successful progressive pass (proxy)",
    "shot": "Shot",
    "successful_pass_target_xthreat_proxy": "Successful-pass target xThreat (proxy)",
    "teammate_received_in_space": "Teammate received in space",
    "teammate_separation_gain_proxy_m": "Teammate separation gain (m, proxy)",
}

# These are the only confirmatory tests in the experiment. Every other
# outcome/horizon combination remains exploratory.
PRIMARY_TESTS: tuple[tuple[str, str], ...] = (
    ("5s", "ball_progression_m"),
    ("10s", "pitch_value_change_proxy"),
    ("10s", "teammate_received_in_space"),
)

INVOLVEMENT_KEY_COLUMNS = (
    "match_id",
    "team",
    "player_id",
    "period",
    "start_frame",
    "end_frame",
)

EVENT_COLUMNS = {
    "attacking_side",
    "end_type",
    "event_type",
    "first_line_break",
    "frame_end",
    "frame_start",
    "last_line_break",
    "n_opponents_bypassed",
    "pass_distance",
    "pass_outcome",
    "period",
    "player_id",
    "player_targeted_xthreat",
    "received",
    "received_in_space",
    "second_last_line_break",
    "separation_gain",
    "team_id",
    "x_end",
    "x_start",
}


@dataclass(frozen=True)
class PredictiveValueConfig:
    """Configuration for the limited forward-outcome experiment."""

    horizons_s: tuple[float, ...] = (3.0, 5.0, 10.0)
    include_possession_end: bool = True
    bootstrap_iterations: int = 500
    random_seed: int = 20260716
    minimum_model_rows: int = 300
    minimum_binary_events: int = 20


def assign_gravity_groups(involvements: pd.DataFrame) -> pd.DataFrame:
    """Assign bottom 25%, middle 50%, and top 25% within match/team/state.

    Local ranking reduces mechanical differences between matches, teams, and
    on-ball versus off-ball involvement types without changing Raw Gravity.
    """

    result = involvements.copy()
    strata = ["match_id", "team", "involvement_state"]
    percentile = result.groupby(strata, dropna=False)["mean_raw_gravity"].rank(
        method="average", pct=True
    )
    result["gravity_percentile_within_stratum"] = percentile
    result["gravity_group"] = np.select(
        [percentile <= 0.25, percentile > 0.75],
        ["bottom", "top"],
        default="middle",
    )
    return result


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


def _identifier(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").astype("Int64")
    return numeric.astype("string")


def make_possession_cluster_id(
    match_id: str | int,
    team: str,
    period: int,
    possession_start_frame: int,
    possession_end_frame: int,
) -> str:
    """Return the stable cluster identifier shared by one team possession."""

    return (
        f"{match_id}:{team}:{int(period)}:"
        f"{int(possession_start_frame)}:{int(possession_end_frame)}"
    )


def fixed_window_end_location(
    time_s: np.ndarray,
    boundary_location: int,
    possession_end_location: int,
    horizon_seconds: float,
) -> int:
    """Cap a fixed future horizon at the current possession's final frame."""

    desired_time = float(time_s[boundary_location]) + float(horizon_seconds)
    time_location = int(
        np.searchsorted(np.asarray(time_s, dtype=float), desired_time, side="right") - 1
    )
    return min(time_location, int(possession_end_location))


def possession_retention_for_window(
    horizon_seconds: float | None,
    boundary_time: float,
    possession_end_time: float,
) -> float | bool:
    """Define retention only for fixed horizons, never possession-end windows."""

    if horizon_seconds is None:
        return np.nan
    return bool(
        float(possession_end_time)
        >= float(boundary_time) + float(horizon_seconds) - 1e-6
    )


def zone_entry_from_outside(
    starts_inside: bool, future_inside: Iterable[bool]
) -> float | bool:
    """Count a zone entry only when the ball starts outside that zone."""

    if starts_inside:
        return np.nan
    return bool(np.asarray(list(future_inside), dtype=bool).any())


def oriented_ball_progression(start_x: float, end_x: float) -> float:
    """Measure progression after coordinates are oriented toward opponent goal."""

    return float(end_x) - float(start_x)


def standardize_gravity_predictor(data: pd.DataFrame) -> pd.DataFrame:
    """Create the model predictor from pre-boundary Gravity fields only.

    Outcome coordinates and events are intentionally not referenced here. This
    keeps the predictor/outcome boundary mechanically auditable.
    """

    result = data.copy()
    gravity = pd.to_numeric(result["mean_raw_gravity"], errors="coerce")
    mean = float(gravity.mean())
    scale = float(gravity.std(ddof=0))
    result["gravity_z"] = (gravity - mean) / (scale if scale > 1e-9 else 1.0)
    return result


def _pitch_value_proxy(
    x: float, y: float, pitch_length_m: float, pitch_width_m: float
) -> float:
    """Transparent location-only pitch-value proxy, not a trained xT model."""

    if not np.isfinite(x) or not np.isfinite(y):
        return float("nan")
    progress = float(np.clip(x / pitch_length_m, 0.0, 1.0))
    centrality = 1.0 - float(
        np.clip(abs(y - pitch_width_m / 2.0) / (pitch_width_m / 2.0), 0.0, 1.0)
    )
    return progress**3 * (0.70 + 0.30 * centrality)


def _defensive_compactness(table: pd.DataFrame, players: Iterable[str]) -> np.ndarray:
    """Mean defender distance from the team centroid on every frame."""

    player_list = [
        player
        for player in players
        if f"{player}_x" in table.columns and f"{player}_y" in table.columns
    ]
    if not player_list:
        return np.full(len(table), np.nan)
    x = table[[f"{player}_x" for player in player_list]].to_numpy(dtype=float)
    y = table[[f"{player}_y" for player in player_list]].to_numpy(dtype=float)
    counts = np.isfinite(x) & np.isfinite(y)
    valid_counts = counts.sum(axis=1)
    x_centroid = np.divide(
        np.nansum(x, axis=1), valid_counts, out=np.full(len(table), np.nan), where=valid_counts > 0
    )
    y_centroid = np.divide(
        np.nansum(y, axis=1), valid_counts, out=np.full(len(table), np.nan), where=valid_counts > 0
    )
    distance = np.hypot(x - x_centroid[:, None], y - y_centroid[:, None])
    compactness = np.divide(
        np.nansum(distance, axis=1),
        valid_counts,
        out=np.full(len(table), np.nan),
        where=valid_counts >= 5,
    )
    return compactness


def _load_events(path: Path) -> pd.DataFrame:
    events = pd.read_csv(
        path,
        usecols=lambda column: column in EVENT_COLUMNS,
        low_memory=False,
    )
    for column in EVENT_COLUMNS:
        if column not in events:
            events[column] = np.nan
    events["team_id_key"] = _identifier(events["team_id"])
    events["player_id_key"] = _identifier(events["player_id"])
    events["occurrence_frame"] = pd.to_numeric(
        events["frame_end"], errors="coerce"
    ).fillna(pd.to_numeric(events["frame_start"], errors="coerce"))
    for column in ("first_line_break", "second_last_line_break", "last_line_break", "received", "received_in_space"):
        events[column] = _as_bool(events[column])
    for column in (
        "frame_start",
        "frame_end",
        "n_opponents_bypassed",
        "pass_distance",
        "player_targeted_xthreat",
        "separation_gain",
        "x_end",
        "x_start",
    ):
        events[column] = pd.to_numeric(events[column], errors="coerce")
    return events.sort_values(["period", "occurrence_frame"]).reset_index(drop=True)


def _load_phases(path: Path) -> pd.DataFrame:
    phases = pd.read_csv(path, low_memory=False).copy()
    phases["team_id_key"] = _identifier(phases["team_in_possession_id"])
    phases["team_possession_loss_in_phase"] = _as_bool(
        phases["team_possession_loss_in_phase"]
    )
    return phases.sort_values(["period", "frame_start", "frame_end"]).reset_index(drop=True)


def resolve_possession(
    phases: pd.DataFrame,
    period: int,
    boundary_frame: int,
    team_id: str,
) -> dict[str, Any] | None:
    """Resolve the provider phase at the boundary and the possession end.

    Adjacent provider phases for the same team are chained until a labelled
    loss, a frame gap, or a different possessing team.
    """

    period_phases = phases.loc[phases["period"].astype(int) == int(period)].copy()
    candidates = period_phases.loc[
        (period_phases["frame_start"] <= boundary_frame)
        & (period_phases["frame_end"] >= boundary_frame)
        & period_phases["team_id_key"].eq(str(team_id))
    ]
    if candidates.empty:
        return None
    row_index = candidates["frame_start"].astype(float).idxmax()
    location = period_phases.index.get_loc(row_index)
    current = period_phases.iloc[location]
    possession_start = int(current["frame_start"])
    possession_end = int(current["frame_end"])
    phase_type = str(current["team_in_possession_phase_type"])
    if not bool(current["team_possession_loss_in_phase"]):
        for next_location in range(location + 1, len(period_phases)):
            following = period_phases.iloc[next_location]
            if (
                str(following["team_id_key"]) != str(team_id)
                or int(following["frame_start"]) > possession_end + 1
            ):
                break
            possession_end = max(possession_end, int(following["frame_end"]))
            if bool(following["team_possession_loss_in_phase"]):
                break
    return {
        "phase_type": phase_type,
        "possession_start_frame": possession_start,
        "possession_end_frame": possession_end,
    }


def _period_arrays(
    attacking: pd.DataFrame,
    defending: pd.DataFrame,
    defending_players: Iterable[str],
) -> dict[int, dict[str, np.ndarray]]:
    compactness = _defensive_compactness(defending, defending_players)
    table = attacking[
        [
            "period",
            "frame",
            "time_s",
            "ball_x",
            "ball_y",
            "possession_team",
        ]
    ].copy()
    table["defensive_compactness"] = compactness
    result: dict[int, dict[str, np.ndarray]] = {}
    for period, group in table.groupby("period", sort=False):
        group = group.sort_values("frame")
        result[int(period)] = {
            column: group[column].to_numpy()
            for column in (
                "frame",
                "time_s",
                "ball_x",
                "ball_y",
                "possession_team",
                "defensive_compactness",
            )
        }
    return result


def _tracking_possession_bounds(
    possession_labels: np.ndarray,
    boundary_location: int,
    team: str,
) -> tuple[int, int] | None:
    """Return the contiguous frame-level provider-possession run."""

    labels = pd.Series(possession_labels).fillna("").astype(str).str.casefold().to_numpy()
    if labels[boundary_location] != team.casefold():
        return None
    start = boundary_location
    while start > 0 and labels[start - 1] == team.casefold():
        start -= 1
    end = boundary_location
    while end + 1 < len(labels) and labels[end + 1] == team.casefold():
        end += 1
    return start, end


def _future_event_outcomes(
    events: pd.DataFrame,
    boundary_frame: int,
    window_end_frame: int,
    selected_player_id: str,
    team_id: str | None = None,
) -> dict[str, float | bool]:
    future = events.loc[
        events["occurrence_frame"].gt(boundary_frame)
        & events["occurrence_frame"].le(window_end_frame)
    ].copy()
    if team_id is not None:
        if "team_id_key" not in future:
            raise ValueError("team_id_key is required when filtering future events")
        future = future.loc[future["team_id_key"].eq(str(team_id))].copy()
    end_type = future["end_type"].fillna("").astype(str).str.casefold()
    event_type = future["event_type"].fillna("").astype(str).str.casefold()
    successful_pass = end_type.eq("pass") & future["pass_outcome"].fillna("").astype(str).str.casefold().eq("successful")
    line_break = successful_pass & future[
        ["first_line_break", "second_last_line_break", "last_line_break"]
    ].any(axis=1)
    direction = future["attacking_side"].fillna("").astype(str).str.casefold()
    event_progress = np.where(
        direction.eq("right_to_left"),
        future["x_start"] - future["x_end"],
        future["x_end"] - future["x_start"],
    )
    progressive = successful_pass & (
        pd.Series(event_progress, index=future.index).ge(10.0)
        | future["n_opponents_bypassed"].fillna(0.0).ge(1.0)
    )
    teammate_option = event_type.eq("passing_option") & ~future["player_id_key"].eq(
        str(selected_player_id)
    )
    received_teammate = teammate_option & future["received"]
    separation = future.loc[received_teammate, "separation_gain"].dropna()
    xthreat = future.loc[
        successful_pass, "player_targeted_xthreat"
    ].dropna()
    return {
        "shot": bool(end_type.eq("shot").any()),
        "line_breaking_pass": bool(line_break.any()),
        "progressive_pass_proxy": bool(progressive.any()),
        "teammate_received_in_space": bool(
            (teammate_option & future["received_in_space"]).any()
        ),
        "teammate_separation_gain_proxy_m": float(max(0.0, separation.max()))
        if not separation.empty
        else 0.0,
        "successful_pass_target_xthreat_proxy": float(xthreat.sum())
        if not xthreat.empty
        else 0.0,
    }


def _match_outcomes(
    data_root: Path,
    match_id: str,
    involvements: pd.DataFrame,
    config: PredictiveValueConfig,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    adapter = SkillCornerAdapter(data_root)
    tracking = adapter.load_match(match_id)
    match_dir = data_root / "matches" / match_id
    phases = _load_phases(match_dir / f"{match_id}_phases_of_play.csv")
    events = _load_events(match_dir / f"{match_id}_dynamic_events.csv")
    outputs: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()

    for team in ("home", "away"):
        selected_team_id = (
            tracking.home_team_id if team == "home" else tracking.away_team_id
        )
        oriented = tracking.to_tracking_match(team)
        attacking = oriented.team_data(team)
        defending_team = "away" if team == "home" else "home"
        defending = oriented.team_data(defending_team)
        periods = _period_arrays(attacking, defending, oriented.players(defending_team))
        team_involvements = involvements.loc[involvements["team"].eq(team)]

        for item in team_involvements.itertuples(index=False):
            period = int(item.period)
            boundary_frame = int(item.end_frame)
            phase_context = resolve_possession(
                phases, period, boundary_frame, str(selected_team_id)
            )
            arrays = periods.get(period)
            if arrays is None:
                exclusions["missing_tracking_period"] += 1
                continue
            frames = arrays["frame"].astype(int)
            boundary_location = int(np.searchsorted(frames, boundary_frame))
            if (
                boundary_location >= len(frames)
                or int(frames[boundary_location]) != boundary_frame
            ):
                exclusions["missing_boundary_frame"] += 1
                continue
            start_x = float(arrays["ball_x"][boundary_location])
            start_y = float(arrays["ball_y"][boundary_location])
            boundary_time = float(arrays["time_s"][boundary_location])
            if not np.isfinite(start_x) or not np.isfinite(start_y):
                exclusions["missing_boundary_ball"] += 1
                continue
            possession_bounds = _tracking_possession_bounds(
                arrays["possession_team"], boundary_location, team
            )
            if possession_bounds is None:
                exclusions["boundary_not_in_provider_team_possession"] += 1
                continue
            possession_start_location, possession_end_location = possession_bounds
            if possession_end_location <= boundary_location:
                exclusions["no_future_possession_frames"] += 1
                continue

            phase_type = (
                str(phase_context["phase_type"])
                if phase_context is not None
                else "unknown"
            )
            possession_start_frame = int(frames[possession_start_location])
            possession_end_frame = int(frames[possession_end_location])
            horizon_specs: list[tuple[str, float | None]] = [
                (f"{horizon:g}s", horizon) for horizon in config.horizons_s
            ]
            if config.include_possession_end:
                horizon_specs.append(("possession_end", None))
            period_events = events.loc[events["period"].astype(int).eq(period)]

            for horizon_label, horizon_seconds in horizon_specs:
                if horizon_seconds is None:
                    end_location = possession_end_location
                else:
                    desired_time = boundary_time + horizon_seconds
                    end_location = fixed_window_end_location(
                        arrays["time_s"].astype(float),
                        boundary_location,
                        possession_end_location,
                        horizon_seconds,
                    )
                retained = possession_retention_for_window(
                    horizon_seconds,
                    boundary_time,
                    float(arrays["time_s"][possession_end_location]),
                )
                if end_location <= boundary_location:
                    continue
                future_slice = slice(boundary_location + 1, end_location + 1)
                future_x = arrays["ball_x"][future_slice].astype(float)
                future_y = arrays["ball_y"][future_slice].astype(float)
                finite = np.isfinite(future_x) & np.isfinite(future_y)
                if not finite.any():
                    continue
                last_finite = int(np.flatnonzero(finite)[-1])
                end_x = float(future_x[last_finite])
                end_y = float(future_y[last_finite])
                valid_future_x = future_x[finite]
                attacking_third_start = start_x >= 2.0 * oriented.pitch_length_m / 3.0
                penalty_y_low = (oriented.pitch_width_m - 40.32) / 2.0
                penalty_y_high = oriented.pitch_width_m - penalty_y_low
                penalty_area_start = (
                    start_x >= oriented.pitch_length_m - 16.5
                    and penalty_y_low <= start_y <= penalty_y_high
                )
                future_penalty = (
                    (future_x >= oriented.pitch_length_m - 16.5)
                    & (future_y >= penalty_y_low)
                    & (future_y <= penalty_y_high)
                )
                window_end_frame = int(frames[end_location])
                event_outcomes = _future_event_outcomes(
                    period_events,
                    boundary_frame,
                    window_end_frame,
                    str(item.player_id),
                    str(selected_team_id),
                )
                start_compactness = float(
                    arrays["defensive_compactness"][boundary_location]
                )
                end_compactness = float(
                    arrays["defensive_compactness"][end_location]
                )
                base = item._asdict()
                outputs.append(
                    {
                        **base,
                        "horizon": horizon_label,
                        "horizon_seconds": horizon_seconds,
                        "predictor_boundary_frame": boundary_frame,
                        "outcome_start_frame": int(frames[boundary_location + 1]),
                        "outcome_end_frame": window_end_frame,
                        "actual_window_seconds": float(
                            arrays["time_s"][end_location] - boundary_time
                        ),
                        "phase_type": phase_type,
                        "transition_phase": phase_type in {"transition", "quick_break"},
                        "set_piece": phase_type == "set_play",
                        "possession_start_frame": possession_start_frame,
                        "possession_end_frame": possession_end_frame,
                        "possession_key": make_possession_cluster_id(
                            match_id,
                            team,
                            period,
                            possession_start_frame,
                            possession_end_frame,
                        ),
                        "start_ball_x_m": start_x,
                        "start_ball_y_m": start_y,
                        "start_ball_centrality": 1.0
                        - min(
                            1.0,
                            abs(start_y - oriented.pitch_width_m / 2.0)
                            / (oriented.pitch_width_m / 2.0),
                        ),
                        "ball_progression_m": oriented_ball_progression(
                            start_x, end_x
                        ),
                        "maximum_ball_progression_m": float(
                            np.nanmax(valid_future_x) - start_x
                        ),
                        "attacking_third_entry": zone_entry_from_outside(
                            attacking_third_start,
                            valid_future_x
                            >= 2.0 * oriented.pitch_length_m / 3.0,
                        ),
                        "penalty_area_entry": zone_entry_from_outside(
                            penalty_area_start, future_penalty[finite]
                        ),
                        "possession_retained": retained,
                        "defensive_compactness_change_m": end_compactness
                        - start_compactness
                        if np.isfinite(start_compactness)
                        and np.isfinite(end_compactness)
                        else np.nan,
                        "pitch_value_change_proxy": _pitch_value_proxy(
                            end_x,
                            end_y,
                            oriented.pitch_length_m,
                            oriented.pitch_width_m,
                        )
                        - _pitch_value_proxy(
                            start_x,
                            start_y,
                            oriented.pitch_length_m,
                            oriented.pitch_width_m,
                        ),
                        **event_outcomes,
                    }
                )
    return outputs, exclusions


def construct_future_outcomes(
    data_root: str | Path,
    involvements: pd.DataFrame,
    config: PredictiveValueConfig | None = None,
) -> tuple[pd.DataFrame, Counter[str]]:
    """Construct all post-boundary outcomes without recalculating Gravity."""

    config = config or PredictiveValueConfig()
    data_root = Path(data_root)
    rows: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    match_ids = sorted(involvements["match_id"].astype(str).unique())
    for index, match_id in enumerate(match_ids, start=1):
        print(f"[{index}/{len(match_ids)}] future outcomes for match {match_id}", flush=True)
        match_rows, match_exclusions = _match_outcomes(
            data_root,
            match_id,
            involvements.loc[involvements["match_id"].astype(str).eq(match_id)],
            config,
        )
        rows.extend(match_rows)
        exclusions.update(match_exclusions)
    outcomes = pd.DataFrame(rows)
    if outcomes.empty:
        raise ValueError("no leakage-safe future-outcome windows could be constructed")
    return outcomes, exclusions


def _cluster_bootstrap_difference(
    data: pd.DataFrame,
    outcome: str,
    iterations: int,
    seed: int,
) -> tuple[float, float] | tuple[None, None]:
    subset = data.loc[
        data["gravity_group"].isin(["top", "bottom"]),
        ["possession_key", "gravity_group", outcome],
    ].dropna()
    if subset.empty:
        return None, None
    aggregation = subset.groupby(["possession_key", "gravity_group"])[outcome].agg(
        ["sum", "count"]
    )
    clusters = aggregation.index.get_level_values(0).unique()
    if len(clusters) < 10:
        return None, None
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for group in ("top", "bottom"):
        group_table = aggregation.xs(group, level=1, drop_level=True) if group in aggregation.index.get_level_values(1) else pd.DataFrame(columns=["sum", "count"])
        aligned = group_table.reindex(clusters).fillna(0.0)
        arrays[group] = (
            aligned["sum"].to_numpy(dtype=float),
            aligned["count"].to_numpy(dtype=float),
        )
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    for _ in range(iterations):
        sample = rng.integers(0, len(clusters), size=len(clusters))
        means: dict[str, float] = {}
        for group in ("top", "bottom"):
            sums, counts = arrays[group]
            denominator = counts[sample].sum()
            means[group] = sums[sample].sum() / denominator if denominator else np.nan
        if np.isfinite(means["top"]) and np.isfinite(means["bottom"]):
            differences.append(means["top"] - means["bottom"])
    if len(differences) < max(20, iterations // 2):
        return None, None
    return (
        float(np.quantile(differences, 0.025)),
        float(np.quantile(differences, 0.975)),
    )


def quartile_descriptives(
    outcomes: pd.DataFrame,
    config: PredictiveValueConfig | None = None,
) -> pd.DataFrame:
    """Return group means and cluster-bootstrap top-minus-bottom intervals."""

    config = config or PredictiveValueConfig()
    rows: list[dict[str, Any]] = []
    outcome_names = sorted(BINARY_OUTCOMES | CONTINUOUS_OUTCOMES)
    for horizon, horizon_data in outcomes.groupby("horizon", sort=False):
        for outcome in outcome_names:
            if outcome not in horizon_data:
                continue
            values = horizon_data[["gravity_group", "possession_key", outcome]].dropna()
            means = values.groupby("gravity_group")[outcome].mean()
            counts = values.groupby("gravity_group")[outcome].count()
            ci_low, ci_high = _cluster_bootstrap_difference(
                values,
                outcome,
                config.bootstrap_iterations,
                seed=config.random_seed + zlib.crc32(f"{horizon}:{outcome}".encode()),
            )
            rows.append(
                {
                    "horizon": horizon,
                    "outcome": outcome,
                    "outcome_type": "binary" if outcome in BINARY_OUTCOMES else "continuous",
                    "bottom_mean": means.get("bottom", np.nan),
                    "middle_mean": means.get("middle", np.nan),
                    "top_mean": means.get("top", np.nan),
                    "top_minus_bottom": means.get("top", np.nan)
                    - means.get("bottom", np.nan),
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                    "bottom_n": int(counts.get("bottom", 0)),
                    "middle_n": int(counts.get("middle", 0)),
                    "top_n": int(counts.get("top", 0)),
                }
            )
    return pd.DataFrame(rows)


def _design_matrix(data: pd.DataFrame, variant: str) -> tuple[np.ndarray, list[str]]:
    matrix = pd.DataFrame(index=data.index)
    matrix["gravity_z"] = data["gravity_z"].astype(float)
    if variant in {"location_controlled", "fully_controlled", "fully_controlled_open_play"}:
        for column in ("start_ball_x_m", "start_ball_centrality"):
            values = pd.to_numeric(data[column], errors="coerce")
            scale = float(values.std(ddof=0))
            matrix[column] = (values - values.mean()) / (scale if scale > 1e-9 else 1.0)
    if variant in {"fully_controlled", "fully_controlled_open_play"}:
        for column in ("mean_data_confidence", "duration_s"):
            values = pd.to_numeric(data[column], errors="coerce")
            if column == "duration_s":
                values = np.log1p(np.maximum(values, 0.0))
            scale = float(values.std(ddof=0))
            matrix[column] = (values - values.mean()) / (scale if scale > 1e-9 else 1.0)
        matrix["on_ball"] = data["involvement_state"].eq("on_ball").astype(float)
        matrix["transition_phase"] = data["transition_phase"].astype(float)
        matrix["set_piece"] = data["set_piece"].astype(float)
        categories = pd.DataFrame(
            {
                "match_team": data["match_id"].astype(str) + "_" + data["team"].astype(str),
                "position_group": data["position_group"].fillna("Unknown").astype(str),
            },
            index=data.index,
        )
        dummies = pd.get_dummies(categories, drop_first=True, dtype=float)
        matrix = pd.concat([matrix, dummies], axis=1)
    matrix = matrix.replace([np.inf, -np.inf], np.nan)
    for column in matrix:
        matrix[column] = matrix[column].fillna(matrix[column].median())
    matrix.insert(0, "intercept", 1.0)
    variable = [
        column
        for column in matrix.columns
        if column == "intercept" or float(matrix[column].std(ddof=0)) > 1e-12
    ]
    return matrix[variable].to_numpy(dtype=float), variable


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


def _fit_effect(data: pd.DataFrame, outcome: str, variant: str) -> dict[str, Any] | None:
    subset = data.dropna(subset=[outcome, "gravity_z", "possession_key"]).copy()
    if variant == "fully_controlled_open_play":
        subset = subset.loc[~subset["set_piece"]].copy()
    if len(subset) < 50:
        return None
    x, names = _design_matrix(subset, variant)
    predictor_index = names.index("gravity_z")
    y = pd.to_numeric(subset[outcome], errors="coerce").to_numpy(dtype=float)
    clusters = subset["possession_key"].astype(str).to_numpy()
    if outcome in BINARY_OUTCOMES:
        events = int(np.nansum(y))
        if events < 2 or len(y) - events < 2:
            return None
        model = LogisticRegression(
            penalty=None,
            fit_intercept=False,
            solver="lbfgs",
            max_iter=1000,
        ).fit(x, y.astype(int))
        coefficient = model.coef_.ravel()
        probability = model.predict_proba(x)[:, 1]
        weighted_information = x.T @ (x * (probability * (1.0 - probability))[:, None])
        bread = np.linalg.pinv(weighted_information)
        covariance = _cluster_covariance(x, y - probability, clusters, bread)
        effect_type = "log_odds"
    else:
        events = None
        coefficient = np.linalg.pinv(x) @ y
        residual = y - x @ coefficient
        bread = np.linalg.pinv(x.T @ x)
        covariance = _cluster_covariance(x, residual, clusters, bread)
        effect_type = "linear"
    effect = float(coefficient[predictor_index])
    standard_error = float(np.sqrt(max(covariance[predictor_index, predictor_index], 0.0)))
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
        "odds_ratio_ci_low": math.exp(ci_low) if effect_type == "log_odds" else np.nan,
        "odds_ratio_ci_high": math.exp(ci_high) if effect_type == "log_odds" else np.nan,
        "n": len(subset),
        "event_count": events,
        "cluster_count": int(pd.Series(clusters).nunique()),
    }


def fit_interpretable_models(
    outcomes: pd.DataFrame,
    config: PredictiveValueConfig | None = None,
) -> pd.DataFrame:
    """Fit unadjusted, location-controlled, full, and open-play models."""

    config = config or PredictiveValueConfig()
    rows: list[dict[str, Any]] = []
    outcome_names = sorted(BINARY_OUTCOMES | CONTINUOUS_OUTCOMES)
    for horizon, horizon_data in outcomes.groupby("horizon", sort=False):
        for outcome in outcome_names:
            if outcome not in horizon_data:
                continue
            available = horizon_data[outcome].notna().sum()
            events = (
                int(pd.to_numeric(horizon_data[outcome], errors="coerce").fillna(0).sum())
                if outcome in BINARY_OUTCOMES
                else None
            )
            if available < config.minimum_model_rows:
                continue
            if outcome in BINARY_OUTCOMES and (
                events is None or events < config.minimum_binary_events
            ):
                continue
            for variant in (
                "unadjusted",
                "location_controlled",
                "fully_controlled",
                "fully_controlled_open_play",
            ):
                fitted = _fit_effect(horizon_data, outcome, variant)
                if fitted is not None:
                    rows.append(
                        {
                            "horizon": horizon,
                            "outcome": outcome,
                            "model": variant,
                            **fitted,
                        }
                    )
    return pd.DataFrame(rows)


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values in original order."""

    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite_locations = np.flatnonzero(np.isfinite(values))
    if not len(finite_locations):
        return adjusted
    order = finite_locations[np.argsort(values[finite_locations])]
    ranked = values[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[order] = np.clip(ranked, 0.0, 1.0)
    return adjusted


def annotate_primary_tests(models: pd.DataFrame) -> pd.DataFrame:
    """Mark the three confirmatory rows and apply one BH correction family."""

    result = models.copy()
    result["primary_test"] = False
    result["p_value_adjusted_bh"] = np.nan
    result["held_out_match"] = pd.NA
    primary_mask = result["model"].eq("fully_controlled") & pd.Series(
        list(zip(result["horizon"], result["outcome"])), index=result.index
    ).isin(PRIMARY_TESTS)
    result.loc[primary_mask, "primary_test"] = True
    result.loc[primary_mask, "p_value_adjusted_bh"] = benjamini_hochberg(
        result.loc[primary_mask, "p_value"]
    )
    return result


def leave_one_match_out_models(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Refit each primary fully controlled model after omitting each match."""

    rows: list[dict[str, Any]] = []
    matches = sorted(outcomes["match_id"].astype(str).unique())
    for horizon, outcome in PRIMARY_TESTS:
        horizon_data = outcomes.loc[outcomes["horizon"].eq(horizon)].copy()
        for held_out_match in matches:
            sample = horizon_data.loc[
                ~horizon_data["match_id"].astype(str).eq(held_out_match)
            ].copy()
            sample = standardize_gravity_predictor(sample)
            fitted = _fit_effect(sample, outcome, "fully_controlled")
            if fitted is None:
                continue
            rows.append(
                {
                    "horizon": horizon,
                    "outcome": outcome,
                    "model": "fully_controlled_leave_one_match_out",
                    "primary_test": True,
                    "p_value_adjusted_bh": np.nan,
                    "held_out_match": held_out_match,
                    **fitted,
                }
            )
    return pd.DataFrame(rows)


def summarize_leave_one_match_out(models: pd.DataFrame) -> pd.DataFrame:
    """Summarize coefficient-sign and significance stability by primary test."""

    base = models.loc[
        models["model"].eq("fully_controlled") & models["primary_test"]
    ]
    lomo = models.loc[
        models["model"].eq("fully_controlled_leave_one_match_out")
    ]
    rows: list[dict[str, Any]] = []
    for row in base.itertuples(index=False):
        variants = lomo.loc[
            lomo["horizon"].eq(row.horizon) & lomo["outcome"].eq(row.outcome)
        ].copy()
        base_sign = float(np.sign(row.coefficient))
        variants["sign_matches_full"] = np.sign(variants["coefficient"]).eq(base_sign)
        sign_driver_matches = variants.loc[
            ~variants["sign_matches_full"], "held_out_match"
        ].astype(str).tolist()
        significance_sensitive_matches: list[str] = []
        if np.isfinite(row.p_value) and row.p_value < 0.05:
            significance_sensitive_matches = variants.loc[
                variants["p_value"].ge(0.05), "held_out_match"
            ].astype(str).tolist()
        rows.append(
            {
                "horizon": row.horizon,
                "outcome": row.outcome,
                "lomo_refits": len(variants),
                "sign_stability": float(variants["sign_matches_full"].mean())
                if len(variants)
                else np.nan,
                "coefficient_min": float(variants["coefficient"].min())
                if len(variants)
                else np.nan,
                "coefficient_max": float(variants["coefficient"].max())
                if len(variants)
                else np.nan,
                "sign_driver_matches": ",".join(sign_driver_matches),
                "significance_sensitive_matches": ",".join(
                    significance_sensitive_matches
                ),
                "single_match_sign_driver": bool(sign_driver_matches),
            }
        )
    return pd.DataFrame(rows)


def primary_result_table(models: pd.DataFrame) -> pd.DataFrame:
    """Combine controlled, open-play, location, and robustness estimates."""

    primary = models.loc[
        models["model"].eq("fully_controlled") & models["primary_test"]
    ].copy()
    open_play = models.loc[
        models["model"].eq("fully_controlled_open_play")
        & pd.Series(
            list(zip(models["horizon"], models["outcome"])), index=models.index
        ).isin(PRIMARY_TESTS)
    ][
        ["horizon", "outcome", "coefficient", "ci_low", "ci_high", "p_value", "n"]
    ].rename(
        columns={
            "coefficient": "open_play_coefficient",
            "ci_low": "open_play_ci_low",
            "ci_high": "open_play_ci_high",
            "p_value": "open_play_p_value",
            "n": "open_play_n",
        }
    )
    location = models.loc[
        models["model"].eq("location_controlled")
        & pd.Series(
            list(zip(models["horizon"], models["outcome"])), index=models.index
        ).isin(PRIMARY_TESTS)
    ][["horizon", "outcome", "coefficient", "p_value"]].rename(
        columns={
            "coefficient": "location_controlled_coefficient",
            "p_value": "location_controlled_p_value",
        }
    )
    unadjusted = models.loc[
        models["model"].eq("unadjusted")
        & pd.Series(
            list(zip(models["horizon"], models["outcome"])), index=models.index
        ).isin(PRIMARY_TESTS)
    ][["horizon", "outcome", "coefficient", "p_value"]].rename(
        columns={
            "coefficient": "unadjusted_coefficient",
            "p_value": "unadjusted_p_value",
        }
    )
    lomo = summarize_leave_one_match_out(models)
    return (
        primary.merge(open_play, on=["horizon", "outcome"], how="left")
        .merge(unadjusted, on=["horizon", "outcome"], how="left")
        .merge(location, on=["horizon", "outcome"], how="left")
        .merge(lomo, on=["horizon", "outcome"], how="left")
    )


def classify_primary_results(primary: pd.DataFrame) -> str:
    """Classify only the pre-specified controlled primary-test evidence."""

    if len(primary) != len(PRIMARY_TESTS) or primary["n"].min() < 300:
        return "insufficient_sample"
    significant = primary["p_value_adjusted_bh"].lt(0.05)
    positive_robust = (
        significant
        & primary["coefficient"].gt(0.0)
        & primary["open_play_coefficient"].gt(0.0)
        & primary["sign_stability"].ge(0.8)
        & ~primary["single_match_sign_driver"].fillna(True)
    )
    significant_negative = significant & primary["coefficient"].lt(0.0)
    negative_robust = (
        significant_negative
        & primary["open_play_coefficient"].lt(0.0)
        & primary["sign_stability"].ge(0.8)
        & ~primary["single_match_sign_driver"].fillna(True)
    )
    if positive_robust.sum() >= 2 and not significant_negative.any():
        return "provisional_positive"
    if negative_robust.all():
        return "evidence_against_positive_outcome_hypothesis"
    if not significant.any():
        return "null"
    return "directionally_inconsistent"


def _format_mean(value: float, binary: bool) -> str:
    if not np.isfinite(value):
        return "n/a"
    return f"{100.0 * value:.2f}%" if binary else f"{value:.3f}"


def _report(
    outcomes: pd.DataFrame,
    descriptives: pd.DataFrame,
    models: pd.DataFrame,
    exclusions: Counter[str],
    input_involvements: int,
    config: PredictiveValueConfig,
) -> tuple[str, str]:
    primary = primary_result_table(models)
    assessment = classify_primary_results(primary)
    conclusion = {
        "provisional_positive": (
            "At least two primary outcomes show positive, FDR-adjusted, open-play and "
            "leave-one-match-out-stable associations within this sample."
        ),
        "evidence_against_positive_outcome_hypothesis": (
            "All three primary outcomes show significant, FDR-adjusted negative "
            "associations with negative open-play estimates and stable negative signs "
            "across leave-one-match-out refits. This is evidence against the positive "
            "immediate-outcome hypothesis, not evidence that Gravity causes worse outcomes."
        ),
        "directionally_inconsistent": (
            "The primary evidence is directional or statistically detectable but does not "
            "provide consistent positive support for improved attacking outcomes."
        ),
        "null": (
            "None of the three controlled primary tests is detectable after the specified "
            "false-discovery-rate correction."
        ),
        "insufficient_sample": (
            "At least one primary controlled model does not meet the pre-specified minimum "
            "sample requirement."
        ),
    }[assessment]
    unique_involvements = outcomes[list(INVOLVEMENT_KEY_COLUMNS)].drop_duplicates()
    location_sensitive = primary.loc[
        primary["unadjusted_p_value"].lt(0.05)
        & (
            primary["location_controlled_p_value"].ge(0.05)
            | np.sign(primary["unadjusted_coefficient"]).ne(
                np.sign(primary["location_controlled_coefficient"])
            )
        )
    ]
    set_piece_sensitive = primary.loc[
        primary["p_value"].lt(0.05)
        & (
            primary["open_play_p_value"].ge(0.05)
            | np.sign(primary["coefficient"]).ne(
                np.sign(primary["open_play_coefficient"])
            )
        )
    ]
    sign_driven = primary.loc[primary["single_match_sign_driver"].fillna(True)]
    lines = [
        "# Football Gravity Predictive-Value Experiment",
        "",
        "## Research question",
        "",
        "Do higher-Gravity attacking involvements predict improved attacking outcomes over the following 5–10 seconds? This is an in-sample association study, not out-of-sample prediction and not a causal estimate.",
        "",
        "## Leakage boundary",
        "",
        "The predictor is the involvement's existing `mean_raw_gravity`, calculated only from frames through `end_frame`. The predictor boundary is therefore the final Gravity frame. Every outcome begins strictly at the next tracking frame; timestamped dynamic events are counted only when their occurrence frame is greater than `end_frame`. Fixed windows are capped at the end of the selected team's current possession. No post-boundary event, phase result, or coordinate enters Gravity construction.",
        "",
        "## Sample construction",
        "",
        f"- Input qualifying involvements: {input_involvements:,}.",
        f"- Involvements with at least one valid future window: {len(unique_involvements):,}.",
        f"- Long-form outcome windows: {len(outcomes):,}.",
        f"- Matches: {outcomes['match_id'].nunique()}; player IDs: {outcomes['player_id'].nunique()}; possession clusters: {outcomes['possession_key'].nunique():,}.",
        f"- Primary model rows: {len(primary)}; primary FDR family size: {len(PRIMARY_TESTS)}.",
        "- Gravity groups are bottom 25%, middle 50%, and top 25% within match, team, and on/off-ball state.",
        "- Player-match eligibility was inherited from the prior calibration thresholds; the Gravity formula was not recalculated or changed.",
    ]
    if exclusions:
        lines.append(
            "- Boundary exclusions: "
            + ", ".join(f"{name}={count:,}" for name, count in sorted(exclusions.items()))
            + "."
        )
    lines.extend(
        [
            "",
            "## Outcome definitions",
            "",
            "- **Ball progression:** change in standardized ball x-position toward the opponent's goal; maximum progression records the furthest point reached.",
            "- **Third and penalty-area entry:** a crossing from outside to inside the relevant zone. Involvements already inside are excluded from that outcome's denominator.",
            "- **Line-breaking pass and shot:** timestamped SkillCorner dynamic events occurring after the boundary.",
            "- **Progressive pass proxy:** a successful pass moving at least 10 m toward goal or bypassing at least one opponent.",
            "- **Possession retention:** the possession survives the complete fixed horizon. It is not defined for the possession-end window.",
            "- **Teammate reception in space:** a future SkillCorner passing-option event marked `received_in_space` for a teammate.",
            "- **Separation gain proxy:** maximum positive SkillCorner separation gain for a teammate who subsequently received.",
            "- **Defensive compactness proxy:** change in mean defender distance from the defensive centroid.",
            "- **Pitch-value proxy:** change in a transparent location-only value increasing with goal proximity and centrality; it is not a trained xT model.",
            "- **Target-xThreat proxy:** summed SkillCorner `player_targeted_xthreat` on successful future passes.",
            "",
            "## Primary outcomes and descriptive results",
            "",
            "The confirmatory hierarchy is limited to five-second ball progression, ten-second pitch-value-proxy change, and ten-second teammate reception in space. All other combinations are exploratory. Top-minus-bottom intervals use possession-cluster bootstrap resampling.",
            "",
            "| Horizon | Outcome | Bottom | Middle | Top | Top − bottom | 95% bootstrap CI |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    selected_descriptives = descriptives.loc[
        pd.Series(
            list(zip(descriptives["horizon"], descriptives["outcome"])),
            index=descriptives.index,
        ).isin(PRIMARY_TESTS)
    ]
    for row in selected_descriptives.itertuples(index=False):
        binary = row.outcome_type == "binary"
        lines.append(
            f"| {row.horizon} | {OUTCOME_LABELS[row.outcome]} | "
            f"{_format_mean(row.bottom_mean, binary)} | "
            f"{_format_mean(row.middle_mean, binary)} | "
            f"{_format_mean(row.top_mean, binary)} | "
            f"{_format_mean(row.top_minus_bottom, binary)} | "
            f"[{_format_mean(row.bootstrap_ci_low, binary)}, {_format_mean(row.bootstrap_ci_high, binary)}] |"
        )
    lines.extend(
        [
            "",
            "## Controlled primary models",
            "",
            "Binary outcomes use logistic regression; continuous outcomes use linear regression. Coefficients are per one-standard-deviation increase in mean Raw Gravity. Models control for starting ball x-position and centrality, on/off-ball state, transition, set play, confidence, involvement duration, player role, and match-team fixed effects. Confidence intervals use possession-cluster robust standard errors. BH-adjusted p-values are calculated jointly across exactly these three controlled tests.",
            "",
            "| Horizon | Outcome | Controlled coefficient | 95% CI | n | Events | Raw p | BH-adjusted p | Open-play coefficient | Open-play n | LOMO sign stability |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in primary.sort_values(["horizon", "outcome"]).itertuples(index=False):
        events = "n/a" if pd.isna(row.event_count) else f"{int(row.event_count):,}"
        lines.append(
            f"| {row.horizon} | {OUTCOME_LABELS[row.outcome]} | {row.coefficient:.5f} | "
            f"[{row.ci_low:.5f}, {row.ci_high:.5f}] | {int(row.n):,} | {events} | "
            f"{row.p_value:.4g} | {row.p_value_adjusted_bh:.4g} | "
            f"{row.open_play_coefficient:.5f} | {int(row.open_play_n):,} | "
            f"{100.0 * row.sign_stability:.0f}% |"
        )
    lines.extend(
        [
            "",
            "## Leave-one-match-out robustness",
            "",
            "Each main controlled model was refit ten times, omitting one match at a time.",
            "",
            "| Horizon | Outcome | Refits | Coefficient range | Sign stability | Sign-flip match | Raw-significance-sensitive match |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )
    for row in primary.sort_values(["horizon", "outcome"]).itertuples(index=False):
        lines.append(
            f"| {row.horizon} | {OUTCOME_LABELS[row.outcome]} | {int(row.lomo_refits)} | "
            f"[{row.coefficient_min:.5f}, {row.coefficient_max:.5f}] | "
            f"{100.0 * row.sign_stability:.0f}% | {row.sign_driver_matches or 'none'} | "
            f"{row.significance_sensitive_matches or 'none'} |"
        )
    lines.extend(
        [
            "",
            "## Failure-condition audit",
            "",
            f"- **Sample too small:** {'YES' if len(unique_involvements) < 1000 else 'NO'} for the overall experiment; rare binary outcomes may still be underpowered and are omitted when fewer than {config.minimum_binary_events} events occur.",
            "- **Primary effects sensitive to location controls:** "
            + (", ".join(f"{row.horizon}/{row.outcome}" for row in location_sensitive.itertuples(index=False)) if not location_sensitive.empty else "none flagged")
            + ".",
            "- **Primary effects potentially dependent on set pieces:** "
            + (", ".join(f"{row.horizon}/{row.outcome}" for row in set_piece_sensitive.itertuples(index=False)) if not set_piece_sensitive.empty else "none flagged")
            + ".",
            "- **Primary coefficient sign driven by one match:** "
            + (", ".join(f"{row.horizon}/{row.outcome}" for row in sign_driven.itertuples(index=False)) if not sign_driven.empty else "none flagged")
            + ".",
            "",
            "## Limitations",
            "",
            "This is a small observational sample with repeated players, multiple involvement windows within the same possession, and shared team outcomes across players. Possession clustering reduces but does not eliminate dependence. Dynamic-event labels and extrapolated tracking inherit provider error. Pitch value and space are transparent proxies, not independently trained value models. The three primary tests receive FDR correction, while exploratory estimates should not be read confirmatorily. Player role and spatial controls are coarse; unobserved tactics may explain both Gravity and future outcomes.",
            "",
            "## Assessment",
            "",
            conclusion + " No in-sample association reported here establishes causality or out-of-sample predictive performance.",
            "",
            f"**Experiment classification: `{assessment}`.**",
        ]
    )
    return "\n".join(lines) + "\n", assessment


def analyse_predictive_outcomes(
    outcomes: pd.DataFrame,
    output_dir: str | Path,
    input_involvements: int,
    exclusions: Counter[str] | None = None,
    config: PredictiveValueConfig | None = None,
) -> dict[str, Any]:
    """Fit, robustly audit, and report already constructed future windows."""

    config = config or PredictiveValueConfig()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    outcomes = standardize_gravity_predictor(outcomes)
    descriptives = quartile_descriptives(outcomes, config)
    base_models = annotate_primary_tests(fit_interpretable_models(outcomes, config))
    lomo_models = leave_one_match_out_models(outcomes)
    models = pd.concat([base_models, lomo_models], ignore_index=True, sort=False)
    exclusions = exclusions or Counter()
    report, assessment = _report(
        outcomes,
        descriptives,
        models,
        exclusions,
        input_involvements,
        config,
    )
    outcomes.to_csv(output / "involvement_future_outcomes.csv", index=False)
    descriptives.to_csv(output / "quartile_descriptives.csv", index=False)
    models.to_csv(output / "model_coefficients.csv", index=False)
    (output / "predictive_value_report.md").write_text(report, encoding="utf-8")
    unique_involvements = outcomes[list(INVOLVEMENT_KEY_COLUMNS)].drop_duplicates()
    return {
        "assessment": assessment,
        "input_involvements": input_involvements,
        "analysable_involvements": len(unique_involvements),
        "outcome_rows": len(outcomes),
        "matches": int(outcomes["match_id"].nunique()),
        "players": int(outcomes["player_id"].nunique()),
        "possession_clusters": int(outcomes["possession_key"].nunique()),
        "exclusions": dict(exclusions),
        "report_path": str(output / "predictive_value_report.md"),
    }


def run_predictive_value_experiment(
    data_root: str | Path,
    involvements_path: str | Path,
    performances_path: str | Path,
    output_dir: str | Path,
    config: PredictiveValueConfig | None = None,
) -> dict[str, Any]:
    """Construct all windows, then run the complete predictive experiment."""

    config = config or PredictiveValueConfig()
    involvements = pd.read_csv(involvements_path, low_memory=False)
    performances = pd.read_csv(performances_path, low_memory=False)
    for table in (involvements, performances):
        table["match_id"] = table["match_id"].astype(str)
        table["player_id"] = table["player_id"].astype(str)
    role_columns = ["match_id", "team", "player_id", "position", "position_group"]
    roles = performances[role_columns].drop_duplicates(
        ["match_id", "team", "player_id"]
    )
    involvements = involvements.merge(
        roles,
        on=["match_id", "team", "player_id"],
        how="left",
        validate="many_to_one",
    )
    involvements = assign_gravity_groups(involvements)
    outcomes, exclusions = construct_future_outcomes(data_root, involvements, config)
    return analyse_predictive_outcomes(
        outcomes,
        output_dir,
        len(involvements),
        exclusions=exclusions,
        config=config,
    )
