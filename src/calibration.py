"""Resumable multi-match calibration over SkillCorner Open Data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .adapters.skillcorner import SkillCornerAdapter
from .config import AnalysisConfig
from .gravity import AnalysisResult, analyse_player
from .reporting import summarize_analysis
from .simple_charts import histogram


CACHE_VERSION = "football_gravity_calibration_v4_sustained_commitment"


@dataclass(frozen=True)
class CalibrationThresholds:
    minimum_total_minutes: float = 55.0
    minimum_proxy_attacking_minutes: float = 5.0
    minimum_eligible_attacking_minutes: float = 5.0
    minimum_involvements: int = 10
    minimum_data_confidence: float = 0.65
    frame_sample_per_player: int = 250


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    raise TypeError(type(value).__name__)


def _time_seconds(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    hours, minutes, seconds = str(value).split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _player_total_minutes(record: pd.Series, match_end_s: float) -> float:
    start = _time_seconds(record.get("start_time"))
    end = _time_seconds(record.get("end_time"))
    if start is None:
        return 0.0
    return max(0.0, (match_end_s if end is None else end) - start) / 60.0


def _proxy_attacking_minutes(match: Any, team: str, player_id: str) -> float:
    table = match.team_data(team)
    x = table[f"{player_id}_x"]
    y = table[f"{player_id}_y"]
    ball_x = table["ball_x"]
    ball_y = table["ball_y"]
    context = (
        table["possession_team"].eq(team)
        & ball_x.ge(match.pitch_length_m / 2.0)
        & ball_x.between(0.0, match.pitch_length_m)
        & ball_y.between(0.0, match.pitch_width_m)
    )
    distance = np.hypot(x - ball_x, y - ball_y)
    relevant = context & x.notna() & y.notna() & (
        distance.le(25.0)
        | (
            x.ge(match.pitch_length_m / 2.0)
            & x.ge(ball_x - 15.0)
        )
    )
    return float(relevant.sum()) / 600.0


def _bootstrap_mean_ci(values: np.ndarray, seed: int) -> tuple[float | None, float | None]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 5:
        return None, None
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, finite.size, size=(1000, finite.size))
    means = finite[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _phase_lookup(path: Path) -> dict[int, str]:
    phases = pd.read_csv(path)
    lookup: dict[int, str] = {}
    for row in phases.itertuples():
        for frame in range(int(row.frame_start), int(row.frame_end) + 1):
            lookup[frame] = str(row.team_in_possession_phase_type)
    return lookup


def _analyse_payload(
    result: AnalysisResult,
    display_name: str,
    position: str,
    position_group: str,
    match_id: str,
    team: str,
    total_minutes: float,
    proxy_minutes: float,
    phase_lookup: dict[int, str],
    thresholds: CalibrationThresholds,
) -> dict[str, Any]:
    summary = summarize_analysis(
        result,
        data_source_used="SkillCorner Open Data",
        data_quality_level="Broadcast tracking with confidence-weighted extrapolation",
        match_id=match_id,
        player_display_name=display_name,
    )
    involvements = result.involvements.copy()
    auc = involvements["raw_gravity_auc"].to_numpy(dtype=float)
    ci_low, ci_high = _bootstrap_mean_ci(auc, seed=(int(result.player) if str(result.player).isdigit() else 42))
    eligible = result.frames.loc[result.frames["included"]].copy()
    sample_size = min(thresholds.frame_sample_per_player, len(eligible))
    if sample_size:
        sample = eligible.sample(
            n=sample_size,
            random_state=(int(result.player) if str(result.player).isdigit() else 42) % (2**31 - 1),
        ).copy()
        sample["phase_type"] = sample["frame"].map(phase_lookup).fillna("unknown/out_of_play")
        sample = sample[
            [
                "frame",
                "period",
                "raw_gravity",
                "expected_gravity",
                "gravity_above_expectation",
                "on_ball",
                "relevant_off_ball",
                "committed_defenders",
                "defenders_within_8m",
                "mean_normalized_displacement",
                "distance_to_goal_m",
                "penalty_area",
                "frame_data_confidence",
                "low_confidence_frame",
                "defensive_block_speed_mps",
                "phase_type",
            ]
        ]
        frame_sample = sample.replace({np.nan: None}).to_dict(orient="records")
    else:
        frame_sample = []
    involvement_records = involvements[
        [
            "involvement_id",
            "period",
            "start_frame",
            "end_frame",
            "start_time_s",
            "end_time_s",
            "duration_s",
            "peak_frame",
            "peak_time_s",
            "involvement_state",
            "mean_raw_gravity",
            "peak_raw_gravity",
            "raw_gravity_auc",
            "mean_gravity_above_expectation",
            "maximum_reacting_defenders",
            "average_player_directed_reaction",
            "average_defensive_displacement",
            "mean_data_confidence",
            "second_defender_attracted",
        ]
    ].replace({np.nan: None}).to_dict(orient="records")
    row = {
        "match_id": match_id,
        "team": team,
        "player_id": str(result.player),
        "player": display_name,
        "position": position,
        "position_group": position_group,
        "total_minutes": total_minutes,
        "proxy_attacking_minutes": proxy_minutes,
        "eligible_attacking_minutes": summary["eligible_attacking_minutes"],
        "eligible_frames": summary["eligible_frames"],
        "involvement_count": summary["involvement_count"],
        "average_raw_gravity": summary["average_raw_gravity"],
        "raw_gravity_per_eligible_attacking_minute": summary["raw_gravity_per_eligible_attacking_minute"],
        "raw_gravity_per_involvement": summary["raw_gravity_per_involvement"],
        "on_ball_raw_gravity_per_involvement": summary["on_ball_raw_gravity_per_involvement"],
        "off_ball_raw_gravity_per_involvement": summary["off_ball_raw_gravity_per_involvement"],
        "percentage_involvements_attracting_second_defender": summary["percentage_involvements_attracting_second_defender"],
        "average_defenders_committed": summary["average_defenders_committed"],
        "average_normalized_defensive_displacement": summary["average_normalized_defensive_displacement"],
        "average_expected_gravity": summary["average_expected_gravity"],
        "average_gravity_above_expectation": summary["average_gravity_above_expectation"],
        "peak_raw_gravity": summary["peak_raw_gravity"],
        "data_confidence": summary["average_frame_data_confidence"],
        "low_confidence_frame_percentage": summary["low_confidence_frame_percentage"],
        "raw_gravity_per_involvement_ci_low": ci_low,
        "raw_gravity_per_involvement_ci_high": ci_high,
    }
    reasons = []
    if (row["eligible_attacking_minutes"] or 0.0) < thresholds.minimum_eligible_attacking_minutes:
        reasons.append("eligible_minutes")
    if row["involvement_count"] < thresholds.minimum_involvements:
        reasons.append("involvements")
    if (row["data_confidence"] or 0.0) < thresholds.minimum_data_confidence:
        reasons.append("data_confidence")
    row["passes_calibration_thresholds"] = not reasons
    row["sample_warning"] = "none" if not reasons else "below_minimum_" + "_and_".join(reasons)
    return {
        "cache_version": CACHE_VERSION,
        "metrics": row,
        "frame_sample": frame_sample,
        "involvements": involvement_records,
    }


def _percentile(series: pd.Series) -> pd.Series:
    return 100.0 * series.rank(method="average", pct=True)


def _band(percentile: float) -> str:
    if percentile < 20:
        return "Low defensive pull"
    if percentile < 60:
        return "Typical defensive pull"
    if percentile < 80:
        return "Strong defensive pull"
    if percentile < 95:
        return "Elite within this sample"
    return "Exceptional within this sample"


def _correlation(x: pd.Series, y: pd.Series) -> float | None:
    values = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(values) < 3 or values["x"].nunique() < 2 or values["y"].nunique() < 2:
        return None
    return float(values["x"].corr(values["y"]))


def _aggregate_player_population(
    performances: pd.DataFrame,
    involvements: pd.DataFrame,
) -> pd.DataFrame:
    """Combine repeat SkillCorner player IDs into one comparison-population row."""

    rows: list[dict[str, Any]] = []
    for player_id, group in performances.groupby(performances["player_id"].astype(str)):
        representative = group.nlargest(1, "raw_gravity_per_involvement").iloc[0]
        player_involvements = involvements.loc[
            involvements["player_id"].astype(str) == str(player_id)
        ]
        involvement_auc = player_involvements["raw_gravity_auc"].to_numpy(dtype=float)
        ci_low, ci_high = _bootstrap_mean_ci(
            involvement_auc,
            seed=(int(player_id) if str(player_id).isdigit() else 42),
        )
        eligible_frames = float(group["eligible_frames"].sum())
        eligible_minutes = float(group["eligible_attacking_minutes"].sum())
        total_involvements = int(group["involvement_count"].sum())

        def weighted(column: str, weight: str) -> float | None:
            values = group[column].astype(float)
            weights = group[weight].astype(float)
            finite = values.notna() & weights.gt(0)
            if not finite.any():
                return None
            return float(np.average(values[finite], weights=weights[finite]))

        on_ball = player_involvements.loc[
            player_involvements["involvement_state"] == "on_ball",
            "raw_gravity_auc",
        ]
        off_ball = player_involvements.loc[
            player_involvements["involvement_state"] == "off_ball",
            "raw_gravity_auc",
        ]
        second_share = (
            float(100.0 * player_involvements["second_defender_attracted"].astype(bool).mean())
            if not player_involvements.empty
            else None
        )
        rows.append(
            {
                "match_id": str(representative["match_id"]),
                "team": representative["team"],
                "player_id": str(player_id),
                "player": representative["player"],
                "position": group["position"].mode().iloc[0],
                "position_group": group["position_group"].mode().iloc[0],
                "qualifying_match_count": int(group["match_id"].astype(str).nunique()),
                "qualifying_match_ids": ",".join(sorted(group["match_id"].astype(str).unique())),
                "representative_match_id": str(representative["match_id"]),
                "total_minutes": float(group["total_minutes"].sum()),
                "eligible_attacking_minutes": eligible_minutes,
                "eligible_frames": int(eligible_frames),
                "involvement_count": total_involvements,
                "average_raw_gravity": weighted("average_raw_gravity", "eligible_frames"),
                "raw_gravity_per_eligible_attacking_minute": (
                    float(
                        np.average(
                            group["raw_gravity_per_eligible_attacking_minute"],
                            weights=group["eligible_attacking_minutes"],
                        )
                    )
                    if eligible_minutes > 0
                    else None
                ),
                "raw_gravity_per_involvement": (
                    float(player_involvements["raw_gravity_auc"].mean())
                    if not player_involvements.empty
                    else None
                ),
                "on_ball_raw_gravity_per_involvement": (
                    float(on_ball.mean()) if not on_ball.empty else None
                ),
                "off_ball_raw_gravity_per_involvement": (
                    float(off_ball.mean()) if not off_ball.empty else None
                ),
                "percentage_involvements_attracting_second_defender": second_share,
                "average_defenders_committed": weighted(
                    "average_defenders_committed", "eligible_frames"
                ),
                "average_normalized_defensive_displacement": weighted(
                    "average_normalized_defensive_displacement", "eligible_frames"
                ),
                "average_expected_gravity": weighted(
                    "average_expected_gravity", "eligible_frames"
                ),
                "average_gravity_above_expectation": weighted(
                    "average_gravity_above_expectation", "eligible_frames"
                ),
                "peak_raw_gravity": float(group["peak_raw_gravity"].max()),
                "data_confidence": weighted("data_confidence", "eligible_frames"),
                "low_confidence_frame_percentage": weighted(
                    "low_confidence_frame_percentage", "eligible_frames"
                ),
                "raw_gravity_per_involvement_ci_low": ci_low,
                "raw_gravity_per_involvement_ci_high": ci_high,
                "passes_calibration_thresholds": True,
                "sample_warning": "none",
            }
        )
    return pd.DataFrame(rows)


def run_multi_match_calibration(
    data_root: str | Path,
    match_ids: list[str],
    output_dir: str | Path,
    *,
    thresholds: CalibrationThresholds | None = None,
    config: AnalysisConfig | None = None,
) -> pd.DataFrame:
    """Analyse prequalified outfield players across every supplied match."""

    thresholds = thresholds or CalibrationThresholds()
    config = config or AnalysisConfig()
    data_root = Path(data_root)
    output = Path(output_dir)
    cache = output / "cache"
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    adapter = SkillCornerAdapter(data_root)
    payloads: list[dict[str, Any]] = []
    prequalification_rows: list[dict[str, Any]] = []

    for match_index, match_id in enumerate(match_ids, start=1):
        print(f"[{match_index}/{len(match_ids)}] loading match {match_id}", flush=True)
        tracking = adapter.load_match(match_id)
        phase_lookup = _phase_lookup(
            data_root / "matches" / match_id / f"{match_id}_phases_of_play.csv"
        )
        match_end = float(tracking.frames["time_s"].max())
        for team in ("home", "away"):
            match = tracking.to_tracking_match(team)
            records = tracking.players.loc[
                (tracking.players["team_group"] == team)
                & ~tracking.players["is_goalkeeper"].fillna(False)
            ]
            for record in records.itertuples(index=False):
                player_id = str(record.player_id)
                metadata_row = tracking.player_record(player_id)
                total_minutes = _player_total_minutes(metadata_row, match_end)
                if total_minutes < thresholds.minimum_total_minutes:
                    continue
                proxy_minutes = _proxy_attacking_minutes(match, team, player_id)
                prequalified = proxy_minutes >= thresholds.minimum_proxy_attacking_minutes
                prequalification_rows.append(
                    {
                        "match_id": match_id,
                        "team": team,
                        "player_id": player_id,
                        "player": record.short_name or record.player_name,
                        "position": record.position,
                        "total_minutes": total_minutes,
                        "proxy_attacking_minutes": proxy_minutes,
                        "prequalified": prequalified,
                    }
                )
                if not prequalified:
                    continue
                cache_path = cache / match_id / f"{team}_{player_id}.json"
                payload: dict[str, Any] | None = None
                if cache_path.exists():
                    candidate = json.loads(cache_path.read_text(encoding="utf-8"))
                    if candidate.get("cache_version") == CACHE_VERSION:
                        payload = candidate
                if payload is None:
                    print(f"  analysing {team} {record.short_name or record.player_name} ({player_id})", flush=True)
                    result = analyse_player(match, team, player_id, config=config)
                    payload = _analyse_payload(
                        result,
                        str(record.short_name or record.player_name or player_id),
                        str(record.position),
                        str(record.position_group),
                        match_id,
                        team,
                        total_minutes,
                        proxy_minutes,
                        phase_lookup,
                        thresholds,
                    )
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps(payload, indent=2, default=_json_default),
                        encoding="utf-8",
                    )
                payloads.append(payload)

    prequalification = pd.DataFrame(prequalification_rows)
    prequalification.to_csv(output / "prequalification_audit.csv", index=False)
    all_metrics = pd.DataFrame([payload["metrics"] for payload in payloads])
    all_metrics.to_csv(output / "all_candidate_metrics.csv", index=False)
    if all_metrics.empty:
        raise ValueError(
            "no players passed the total-minute and proxy-attacking-minute prequalification thresholds"
        )
    performances = all_metrics.loc[all_metrics["passes_calibration_thresholds"]].copy()
    if performances.empty:
        raise ValueError(
            "modelled players were found, but none passed the eligible-minute, involvement, and confidence thresholds"
        )
    performances.to_csv(output / "player_match_performances.csv", index=False)

    eligible_ids = set(
        zip(performances["match_id"].astype(str), performances["team"], performances["player_id"].astype(str))
    )
    frame_rows: list[dict[str, Any]] = []
    involvement_rows: list[dict[str, Any]] = []
    for payload in payloads:
        key = (
            str(payload["metrics"]["match_id"]),
            payload["metrics"]["team"],
            str(payload["metrics"]["player_id"]),
        )
        if key not in eligible_ids:
            continue
        for row in payload["frame_sample"]:
            frame_rows.append({**row, **{name: payload["metrics"][name] for name in ("match_id", "team", "player_id", "player")}})
        for row in payload["involvements"]:
            involvement_rows.append({**row, **{name: payload["metrics"][name] for name in ("match_id", "team", "player_id", "player")}})
    frame_sample = pd.DataFrame(frame_rows)
    involvement_sample = pd.DataFrame(involvement_rows)
    frame_sample.to_csv(output / "frame_distribution_sample.csv", index=False)
    involvement_sample.to_csv(output / "all_qualifying_involvements.csv", index=False)
    ranking = _aggregate_player_population(performances, involvement_sample)
    for metric, target in (
        ("raw_gravity_per_involvement", "gravity_per_involvement_percentile"),
        ("raw_gravity_per_eligible_attacking_minute", "gravity_per_eligible_minute_percentile"),
        ("on_ball_raw_gravity_per_involvement", "on_ball_gravity_percentile"),
        ("off_ball_raw_gravity_per_involvement", "off_ball_gravity_percentile"),
    ):
        ranking[target] = _percentile(ranking[metric])
    ranking["provisional_gravity_percentile"] = ranking[
        ["gravity_per_involvement_percentile", "gravity_per_eligible_minute_percentile"]
    ].mean(axis=1)
    ranking["provisional_score_band"] = ranking["provisional_gravity_percentile"].map(_band)
    ranking = ranking.sort_values(
        ["provisional_gravity_percentile", "raw_gravity_per_involvement"],
        ascending=False,
    ).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking.to_csv(output / "player_ranking.csv", index=False)
    _write_distributions(output, ranking, frame_sample, involvement_sample)
    bands = _score_bands(ranking)
    bands.to_csv(output / "provisional_score_bands.csv", index=False)
    failure_modes = _failure_modes(ranking, frame_sample, involvement_sample)
    (output / "failure_mode_checks.json").write_text(
        json.dumps(failure_modes, indent=2, default=_json_default), encoding="utf-8"
    )
    _write_calibration_report(output, ranking, thresholds, bands, failure_modes, prequalification)
    return ranking


def _write_distributions(
    output: Path,
    ranking: pd.DataFrame,
    frames: pd.DataFrame,
    involvements: pd.DataFrame,
) -> None:
    charts = output / "distributions"
    histogram(frames["raw_gravity"].to_numpy(), charts / "raw_gravity_per_frame.png", "Raw Gravity per eligible frame", "Raw Gravity")
    histogram(involvements["raw_gravity_auc"].to_numpy(), charts / "raw_gravity_per_involvement.png", "Gravity per involvement", "Raw Gravity area under curve")
    histogram(ranking["raw_gravity_per_eligible_attacking_minute"].to_numpy(), charts / "gravity_per_eligible_minute.png", "Gravity per eligible attacking minute", "Gravity-seconds per eligible minute")
    histogram(frames["gravity_above_expectation"].to_numpy(), charts / "gravity_above_expectation.png", "Gravity Above Expectation", "Raw minus Expected")
    histogram(frames.loc[frames["on_ball"].astype(bool), "raw_gravity"].to_numpy(), charts / "on_ball_gravity.png", "On-ball Raw Gravity", "Raw Gravity")
    histogram(frames.loc[frames["relevant_off_ball"].astype(bool), "raw_gravity"].to_numpy(), charts / "off_ball_gravity.png", "Relevant off-ball Raw Gravity", "Raw Gravity")
    histogram(frames["committed_defenders"].to_numpy(), charts / "defenders_committed.png", "Defenders committed", "Committed defenders", bins=12)
    histogram(frames["frame_data_confidence"].to_numpy(), charts / "tracking_confidence.png", "Tracking confidence on eligible frames", "Confidence", bins=20)


def _score_bands(ranking: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in (
        "raw_gravity_per_involvement",
        "raw_gravity_per_eligible_attacking_minute",
        "on_ball_raw_gravity_per_involvement",
        "off_ball_raw_gravity_per_involvement",
    ):
        series = ranking[metric].dropna()
        for percentile, label in ((20, "Low defensive pull"), (60, "Typical defensive pull"), (80, "Strong defensive pull"), (95, "Elite within this sample")):
            rows.append({"metric": metric, "percentile_boundary": percentile, "lower_bound": float(series.quantile(percentile / 100.0)), "category_starting_at_boundary": label})
    return pd.DataFrame(rows)


def _failure_modes(
    ranking: pd.DataFrame,
    frames: pd.DataFrame,
    involvements: pd.DataFrame,
) -> dict[str, Any]:
    duration_auc_corr = _correlation(involvements["duration_s"], involvements["raw_gravity_auc"])
    return {
        "eligible_player_count": int(len(ranking)),
        "match_count": int(ranking["match_id"].nunique()),
        "crowding_raw_gravity_correlation": _correlation(frames["defenders_within_8m"], frames["raw_gravity"]),
        "distance_to_goal_raw_gravity_correlation": _correlation(frames["distance_to_goal_m"], frames["raw_gravity"]),
        "eligible_minutes_vs_gravity_per_involvement_correlation": _correlation(ranking["eligible_attacking_minutes"], ranking["raw_gravity_per_involvement"]),
        "tracking_confidence_vs_raw_gravity_correlation": _correlation(frames["frame_data_confidence"], frames["raw_gravity"]),
        "block_speed_vs_raw_gravity_correlation": _correlation(frames["defensive_block_speed_mps"], frames["raw_gravity"]),
        "involvement_duration_vs_auc_correlation": duration_auc_corr,
        "set_piece_share_of_sampled_eligible_frames": float(frames["phase_type"].eq("set_play").mean()),
        "set_piece_share_of_top_five_percent_frames": float(frames.nlargest(max(1, len(frames)//20), "raw_gravity")["phase_type"].eq("set_play").mean()),
        "penalty_area_share_of_top_five_percent_frames": float(frames.nlargest(max(1, len(frames)//20), "raw_gravity")["penalty_area"].astype(bool).mean()),
        "zero_or_near_zero_frame_share": float(frames["raw_gravity"].le(0.01).mean()),
        "low_confidence_share_of_top_five_percent_frames": float(frames.nlargest(max(1, len(frames)//20), "raw_gravity")["low_confidence_frame"].astype(bool).mean()),
        "on_ball_no_committed_defender_share": float((frames["on_ball"].astype(bool) & frames["committed_defenders"].eq(0)).mean()),
        "interpretation": {
            "crowding": "High positive correlation would suggest natural density dominates.",
            "goal_location": "A large negative correlation would suggest proximity to goal dominates.",
            "sample_size": "A large correlation with eligible minutes would indicate normalization failure.",
            "long_involvements": "A large duration/AUC correlation is expected mechanically; per-involvement comparisons should therefore be read with duration diagnostics.",
        },
    }


def _write_calibration_report(
    output: Path,
    ranking: pd.DataFrame,
    thresholds: CalibrationThresholds,
    bands: pd.DataFrame,
    failure_modes: dict[str, Any],
    prequalification: pd.DataFrame,
) -> None:
    lines = [
        "# Football Gravity multi-match calibration",
        "",
        f"Population: {len(ranking)} qualifying outfield players across {ranking['match_id'].nunique()} SkillCorner matches.",
        "",
        "Rankings use a provisional percentile averaging Gravity per involvement and Gravity per eligible "
        "attacking minute. Total Raw Gravity and total match minutes are not ranking inputs.",
        "",
        "## Configurable sample thresholds",
        "",
        f"- Minimum total minutes: {thresholds.minimum_total_minutes:.0f}.",
        f"- Minimum proxy attacking minutes before the expensive model run: {thresholds.minimum_proxy_attacking_minutes:.1f}.",
        f"- Minimum eligible attacking minutes: {thresholds.minimum_eligible_attacking_minutes:.1f}.",
        f"- Minimum qualifying involvements: {thresholds.minimum_involvements}.",
        f"- Minimum average data confidence: {thresholds.minimum_data_confidence:.2f}.",
        f"- Prequalified/modelled candidates: {int(prequalification['prequalified'].sum())}; total-minute candidates inspected: {len(prequalification)}.",
        "",
        "## Player ranking",
        "",
        "| Rank | Player | Appearances | Rep. match | Position | Eligible min | Gravity/min | Gravity/involvement | 95% CI | On-ball/involvement | Off-ball/involvement | 2+ defenders | Confidence | Percentile | Band |",
        "| ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in ranking.itertuples():
        ci = (
            "n/a"
            if pd.isna(row.raw_gravity_per_involvement_ci_low)
            else f"{row.raw_gravity_per_involvement_ci_low:.2f}–{row.raw_gravity_per_involvement_ci_high:.2f}"
        )
        lines.append(
            f"| {row.rank} | {row.player} | {row.qualifying_match_count} | {row.match_id} | {row.position} | {row.eligible_attacking_minutes:.1f} | "
            f"{row.raw_gravity_per_eligible_attacking_minute:.2f} | {row.raw_gravity_per_involvement:.2f} | {ci} | "
            f"{row.on_ball_raw_gravity_per_involvement:.2f} | {row.off_ball_raw_gravity_per_involvement:.2f} | "
            f"{row.percentage_involvements_attracting_second_defender:.1f}% | {row.data_confidence:.2f} | "
            f"{row.provisional_gravity_percentile:.1f} | {row.provisional_score_band} |"
        )
    lines.extend(["", "## Failure-mode diagnostics", ""])
    for key, value in failure_modes.items():
        if key != "interpretation":
            lines.append(f"- {key.replace('_', ' ')}: {value}")
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "The bands are empirical within this 10-match SkillCorner sample. They are not universal player "
            "ratings and should not be compared with other leagues or providers without recalibration. Expected "
            "Gravity remains a rule-based contextual baseline in this run; systematic residual bias is reported "
            "rather than hidden by forcing the player order to look intuitive.",
        ]
    )
    (output / "calibration_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
