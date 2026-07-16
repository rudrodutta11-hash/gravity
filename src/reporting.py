"""Summaries and readable reports for Football Gravity analyses."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import AnalysisConfig
from .gravity import AnalysisResult


def _finite_mean(series: pd.Series) -> float | None:
    value = series.mean()
    return float(value) if np.isfinite(value) else None


def _format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    remaining = seconds - 60 * minutes
    return f"{minutes:02d}:{remaining:05.2f}"


def _minutes_analysed(frames: pd.DataFrame) -> float:
    valid = frames.loc[frames["included"]]
    duration = 0.0
    for _, period_frames in valid.groupby("period"):
        times = period_frames["time_s"].sort_values().to_numpy(dtype=float)
        if len(times) > 1:
            gaps = np.diff(times)
            normal = gaps[(gaps > 0) & (gaps <= 0.2)]
            duration += float(normal.sum())
            if len(normal):
                duration += float(np.median(normal))
    return duration / 60.0


def _integrated_seconds(frames: pd.DataFrame, column: str) -> float:
    """Integrate a frame metric without bridging excluded or missing runs."""

    total = 0.0
    for _, period_frames in frames.groupby("period"):
        ordered = period_frames.sort_values("time_s")
        times = ordered["time_s"].to_numpy(dtype=float)
        values = ordered[column].to_numpy(dtype=float)
        if len(times) < 2:
            continue
        gaps = np.diff(times)
        adjacent = (
            (gaps > 0)
            & (gaps <= 0.2)
            & np.isfinite(values[:-1])
            & np.isfinite(values[1:])
        )
        total += float(
            np.sum(0.5 * (values[:-1][adjacent] + values[1:][adjacent]) * gaps[adjacent])
        )
    return total


def _natural_interpretation(summary: dict[str, Any]) -> str:
    raw = summary["gravity_score"]
    if raw is None:
        return "No valid frames were available for a Football Gravity interpretation."
    split = ""
    on_ball = summary["on_ball_average_raw_gravity"]
    off_ball = summary["off_ball_average_raw_gravity"]
    if on_ball is not None and off_ball is not None:
        split = (
            " Raw Gravity was stronger on the ball."
            if on_ball > off_ball
            else " Raw Gravity was stronger off the ball."
        )
    above = summary["average_gravity_above_expectation"]
    comparison = (
        "above"
        if above is not None and above > 0.05
        else "below"
        if above is not None and above < -0.05
        else "close to"
    )
    return (
        f"The player averaged {raw:.3f} non-negative Raw Gravity across eligible "
        f"attacking frames.{split} Defensive attention was {comparison} the current "
        "contextual expectation. A negative Above Expectation value never means "
        "negative physical Gravity."
    )


def summarize_analysis(
    result: AnalysisResult,
    data_source_used: str = "Direct continuous tracking CSVs",
    data_quality_level: str = "Continuous coordinates; source accuracy not independently verified",
    match_id: str | None = None,
    player_display_name: str | None = None,
) -> dict[str, Any]:
    """Build the complete Phase 2 and personal-MVP summary."""

    frames = result.frames
    included = frames.loc[frames["included"]].copy()
    high_confidence = included.loc[~included["low_confidence_frame"]].copy()
    all_valid = frames.loc[frames["valid_frame"]].copy()
    ranked = included.nlargest(10, "raw_gravity")
    top_timestamps = [
        {
            "period": int(row.period) if pd.notna(row.period) else None,
            "frame": int(row.frame),
            "time_seconds": float(row.time_s),
            "timestamp": _format_time(float(row.time_s)),
            "raw_gravity": float(row.raw_gravity),
            "expected_gravity": float(row.expected_gravity),
            "gravity_above_expectation": float(row.gravity_above_expectation),
            "gravity_state": str(row.gravity_state),
            "data_confidence": float(row.frame_data_confidence),
            "confidence_flag": str(row.confidence_flag),
        }
        for row in ranked.itertuples()
    ]
    on_ball = included.loc[included["on_ball"]]
    off_ball = included.loc[included["relevant_off_ball"]]
    gravity_by_zone: dict[str, Any] = {}
    for zone, group in included.groupby("pitch_zone", dropna=False):
        gravity_by_zone[str(zone)] = {
            "frames": int(len(group)),
            "average_raw_gravity": _finite_mean(group["raw_gravity"]),
            "integrated_raw_gravity_seconds": _integrated_seconds(
                group, "raw_gravity"
            ),
            "average_gravity_above_expectation": _finite_mean(
                group["gravity_above_expectation"]
            ),
        }
    involvement_count = len(result.involvements)
    total_involvement_auc = (
        float(result.involvements["raw_gravity_auc"].sum())
        if involvement_count
        else 0.0
    )
    valid_mask = frames["valid_frame"]
    attacking_context_mask = valid_mask & frames["attacking_context_eligible"]
    all_eligible_mask = valid_mask & frames["is_gravity_eligible"]
    attacking_context_frames = int(attacking_context_mask.sum())
    eligible_minutes = _minutes_analysed(frames)
    on_ball_involvements = result.involvements.loc[
        result.involvements.get("involvement_state", pd.Series(dtype="object")).eq(
            "on_ball"
        )
    ]
    off_ball_involvements = result.involvements.loc[
        result.involvements.get("involvement_state", pd.Series(dtype="object")).eq(
            "off_ball"
        )
    ]
    exclusion_counts = frames.loc[
        valid_mask & ~frames["is_gravity_eligible"],
        "attacking_phase_exclusion_reason",
    ].value_counts()
    summary: dict[str, Any] = {
        "metric_name": "Football Gravity",
        "primary_score_name": "Raw Gravity",
        "gravity_score": _finite_mean(included["raw_gravity"]),
        "gravity_score_scale": "raw_average_attention_units_non_negative",
        "gravity_percentile": None,
        "gravity_percentile_status": "provisional_unavailable_insufficient_comparison_population",
        "match_id": match_id,
        "player": player_display_name or result.player,
        "player_tracking_id": result.player,
        "team": result.team,
        "data_source_used": data_source_used,
        "data_quality_level": data_quality_level,
        "expected_gravity_method": result.expected_gravity_method,
        "involvement_filter": result.involvement_filter,
        "eligible_attacking_minutes": eligible_minutes,
        "player_minutes_analysed": eligible_minutes,
        "valid_frames": int(all_valid.shape[0]),
        "eligible_frames": int(all_eligible_mask.sum()),
        "included_frames": int(included.shape[0]),
        "team_attacking_context_frames": attacking_context_frames,
        "percentage_team_attacking_time_analysed": (
            float(100.0 * len(included) / attacking_context_frames)
            if attacking_context_frames
            else None
        ),
        "on_ball_eligible_frames": int(on_ball.shape[0]),
        "relevant_off_ball_eligible_frames": int(off_ball.shape[0]),
        "excluded_non_attacking_frames": int((valid_mask & ~frames["attacking_context_eligible"]).sum()),
        "excluded_irrelevant_off_ball_frames": int(
            exclusion_counts.get("player_not_in_active_attacking_structure", 0)
        ),
        "eligibility_exclusion_counts": {
            str(reason): int(count) for reason, count in exclusion_counts.items()
        },
        "high_confidence_frames": int(high_confidence.shape[0]),
        "low_confidence_frames": int(included["low_confidence_frame"].sum()),
        "low_confidence_frame_percentage": (
            float(100.0 * included["low_confidence_frame"].mean())
            if not included.empty
            else None
        ),
        "average_frame_data_confidence": _finite_mean(
            included["frame_data_confidence"]
        ),
        "average_directly_detected_player_percentage": _finite_mean(
            included["directly_detected_player_percentage"]
        ),
        "raw_frame_sum_gravity_audit_only": float(included["raw_gravity"].sum()),
        "average_raw_gravity": _finite_mean(included["raw_gravity"]),
        "average_raw_gravity_without_confidence_weighting": _finite_mean(
            included["raw_gravity_unweighted"]
        ),
        "integrated_raw_gravity_seconds": _integrated_seconds(
            included, "raw_gravity"
        ),
        "raw_gravity_per_eligible_attacking_minute": (
            _integrated_seconds(included, "raw_gravity") / eligible_minutes
            if eligible_minutes > 0
            else None
        ),
        "average_raw_gravity_excluding_low_confidence_frames": _finite_mean(
            high_confidence["raw_gravity"]
        ),
        "average_expected_gravity": _finite_mean(included["expected_gravity"]),
        "integrated_expected_gravity_seconds": _integrated_seconds(
            included, "expected_gravity"
        ),
        "average_gravity_above_expectation": _finite_mean(
            included["gravity_above_expectation"]
        ),
        "integrated_gravity_above_expectation_seconds": _integrated_seconds(
            included, "gravity_above_expectation"
        ),
        "average_gravity_above_expectation_excluding_low_confidence_frames": _finite_mean(
            high_confidence["gravity_above_expectation"]
        ),
        "on_ball_average_raw_gravity": _finite_mean(on_ball["raw_gravity"]),
        "off_ball_average_raw_gravity": _finite_mean(off_ball["raw_gravity"]),
        "on_ball_average_gravity_above_expectation": _finite_mean(
            on_ball["gravity_above_expectation"]
        ),
        "off_ball_average_gravity_above_expectation": _finite_mean(
            off_ball["gravity_above_expectation"]
        ),
        "peak_raw_gravity": (
            float(included["raw_gravity"].max()) if not included.empty else None
        ),
        "involvement_count": involvement_count,
        "integrated_raw_gravity_across_involvements": total_involvement_auc,
        "raw_gravity_per_involvement": (
            total_involvement_auc / involvement_count if involvement_count else None
        ),
        "on_ball_raw_gravity_per_involvement": (
            float(on_ball_involvements["raw_gravity_auc"].mean())
            if not on_ball_involvements.empty
            else None
        ),
        "off_ball_raw_gravity_per_involvement": (
            float(off_ball_involvements["raw_gravity_auc"].mean())
            if not off_ball_involvements.empty
            else None
        ),
        "percentage_involvements_attracting_second_defender": (
            float(100.0 * result.involvements["second_defender_attracted"].mean())
            if involvement_count
            else None
        ),
        "average_defenders_attracted_within_8m": _finite_mean(
            included["defenders_within_8m"]
        ),
        "average_closing_defenders": _finite_mean(included["closing_defenders"]),
        "average_defenders_committed": _finite_mean(included["committed_defenders"]),
        "average_normalized_defensive_displacement": _finite_mean(
            included["mean_normalized_displacement"]
        ),
        "average_local_defensive_displacement_m": _finite_mean(
            included["mean_local_displacement_m"]
        ),
        "average_structural_defensive_displacement_m": _finite_mean(
            included["mean_structural_displacement_m"]
        ),
        "average_space_created_proxy": _finite_mean(included["space_created_proxy"]),
        "peak_space_created_proxy": (
            float(included["space_created_proxy"].max()) if not included.empty else None
        ),
        "gravity_by_pitch_zone": gravity_by_zone,
        "top_5_raw_gravity_moments": top_timestamps[:5],
        "top_10_raw_gravity_moments": top_timestamps,
        "top_5_high_confidence_moments": [
            {
                "period": int(row.period),
                "frame": int(row.frame),
                "time_seconds": float(row.time_s),
                "timestamp": _format_time(float(row.time_s)),
                "raw_gravity": float(row.raw_gravity),
                "gravity_above_expectation": float(row.gravity_above_expectation),
                "data_confidence": float(row.frame_data_confidence),
            }
            for row in high_confidence.nlargest(5, "raw_gravity").itertuples()
        ],
        "confidence_warnings": [
            "Reaction likelihood is an interpretable movement heuristic, not causal proof.",
            "Expected Gravity is context-adjusted but not a validated population norm unless a representative learned model is supplied.",
            "Gravity percentile and 0–100 normalization remain provisional until a representative multi-player comparison population exists.",
            "Provider possession and possessing-player labels are used when available; coordinate proximity is only the fallback.",
            "Space Created Proxy is separate from Gravity and does not prove a usable passing lane or teammate advantage.",
            "Extrapolated positions are retained with a configurable lower weight; high-confidence-only metrics exclude flagged frames.",
            "Raw frame sums are audit-only because they depend on tracking frequency; the report uses average and duration-aware integrated Raw Gravity.",
        ],
    }
    summary["natural_language_interpretation"] = _natural_interpretation(summary)
    return summary


def _markdown_report(summary: dict[str, Any], involvements: pd.DataFrame) -> str:
    def value(name: str, digits: int = 3) -> str:
        item = summary.get(name)
        return "n/a" if item is None else f"{item:.{digits}f}"

    lines = [
        f"# Football Gravity report — {summary['player']}",
        "",
        f"- Match ID: {summary.get('match_id') or 'direct files'}",
        f"- Data source: {summary['data_source_used']}",
        f"- Data quality: {summary['data_quality_level']}",
        f"- Eligible attacking minutes: {value('eligible_attacking_minutes', 2)}",
        f"- Expected-Gravity method: {summary['expected_gravity_method']}",
        f"- Analysis filter: {summary['involvement_filter']}",
        f"- Eligible frames: {summary['included_frames']}",
        f"- Team attacking time analysed: {value('percentage_team_attacking_time_analysed', 1)}%",
        f"- On-ball eligible frames: {summary['on_ball_eligible_frames']}",
        f"- Relevant off-ball eligible frames: {summary['relevant_off_ball_eligible_frames']}",
        f"- Excluded non-attacking frames: {summary['excluded_non_attacking_frames']}",
        f"- Excluded irrelevant off-ball frames: {summary['excluded_irrelevant_off_ball_frames']}",
        "",
        "## Headline metrics",
        "",
        f"- Gravity Score (raw, non-negative): {value('gravity_score')}",
        f"- Integrated Raw Gravity: {value('integrated_raw_gravity_seconds')} Gravity-seconds",
        f"- Raw Gravity per eligible attacking minute: {value('raw_gravity_per_eligible_attacking_minute')}",
        f"- Raw Gravity per involvement: {value('raw_gravity_per_involvement')} Gravity-seconds",
        f"- Involvements attracting a second defender: {value('percentage_involvements_attracting_second_defender', 1)}%",
        f"- On-ball Raw Gravity: {value('on_ball_average_raw_gravity')}",
        f"- Relevant off-ball Raw Gravity: {value('off_ball_average_raw_gravity')}",
        f"- Peak Raw Gravity: {value('peak_raw_gravity')}",
        f"- Average defenders committed: {value('average_defenders_committed', 2)}",
        f"- Average defenders within 8 m: {value('average_defenders_attracted_within_8m', 2)}",
        f"- Gravity percentile: provisional — comparison population not yet sufficient",
        f"- Average data confidence: {value('average_frame_data_confidence')}",
        f"- Directly detected relevant players: {value('average_directly_detected_player_percentage', 1)}%",
        f"- Low-confidence frames: {value('low_confidence_frame_percentage', 1)}%",
        f"- High-confidence frames: {summary['high_confidence_frames']}",
        f"- Raw Gravity excluding low-confidence frames: {value('average_raw_gravity_excluding_low_confidence_frames')}",
        "",
        "## Gravity Above Expectation — secondary diagnostic",
        "",
        f"- Average Expected Gravity: {value('average_expected_gravity')}",
        f"- Average Gravity Above Expectation: {value('average_gravity_above_expectation')}",
        f"- Integrated Gravity Above Expectation: {value('integrated_gravity_above_expectation_seconds')} Gravity-seconds",
        f"- High-confidence Gravity Above Expectation: {value('average_gravity_above_expectation_excluding_low_confidence_frames')}",
        "",
        "## Interpretation",
        "",
        summary["natural_language_interpretation"],
        "",
        "## Highest Raw Gravity moments",
        "",
    ]
    for moment in summary["top_5_raw_gravity_moments"]:
        lines.append(
            f"- {moment['timestamp']} — Raw {moment['raw_gravity']:.3f}, "
            f"Expected {moment['expected_gravity']:.3f}, Above Expectation "
            f"{moment['gravity_above_expectation']:.3f}, {moment['gravity_state']}, "
            f"confidence {moment['data_confidence']:.2f}"
        )
    lines.extend(["", "## Highest Raw Gravity involvements", ""])
    if involvements.empty:
        lines.append("No involvement windows met the configured trigger.")
    else:
        for row in involvements.nlargest(5, "peak_raw_gravity").itertuples():
            lines.append(
                f"- {_format_time(row.start_time_s)}–{_format_time(row.end_time_s)}: "
                f"mean Raw {row.mean_raw_gravity:.3f}, peak Raw {row.peak_raw_gravity:.3f}, "
                f"mean Above Expectation {row.mean_gravity_above_expectation:.3f}, "
                f"defenders attracted {row.defenders_attracted:.0f}, "
                f"confidence {row.mean_data_confidence:.2f} ({row.confidence_flag})"
            )
    lines.extend(
        [
            "",
            "## Defensive displacement and space proxy",
            "",
            f"- Average normalized displacement: {value('average_normalized_defensive_displacement')}",
            f"- Average local displacement: {value('average_local_defensive_displacement_m')} m",
            f"- Average structural displacement: {value('average_structural_defensive_displacement_m')} m",
            f"- Average Space Created Proxy: {value('average_space_created_proxy')}",
            "",
            "Space Created Proxy is reported separately and is not added to Football Gravity.",
            "",
            "## Confidence and limitations",
            "",
        ]
    )
    lines.extend(f"- {warning}" for warning in summary["confidence_warnings"])
    return "\n".join(lines) + "\n"


def write_analysis_outputs(
    result: AnalysisResult,
    output_directory: str | Path,
    config: AnalysisConfig | None = None,
    data_source_used: str = "Direct continuous tracking CSVs",
    data_quality_level: str = "Continuous coordinates; source accuracy not independently verified",
    match_id: str | None = None,
    player_display_name: str | None = None,
    include_defender_details: bool = True,
) -> tuple[Path, Path, Path, dict[str, Any]]:
    """Write all audit tables, JSON summary, and readable Markdown report."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    frame_path = output / "frame_metrics.csv"
    defender_path = output / "defender_attention.csv"
    involvement_path = output / "involvements.csv"
    summary_path = output / "summary.json"
    report_path = output / "report.md"
    result.frames.to_csv(frame_path, index=False)
    if include_defender_details:
        result.defenders.to_csv(defender_path, index=False)
    result.involvements.to_csv(involvement_path, index=False)
    summary = summarize_analysis(
        result, data_source_used, data_quality_level, match_id, player_display_name
    )
    if config is not None:
        summary["configuration"] = asdict(config)
    summary["defender_detail_exported"] = include_defender_details
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(
        _markdown_report(summary, result.involvements), encoding="utf-8"
    )
    return frame_path, defender_path, summary_path, summary


def console_summary(summary: dict[str, Any]) -> str:
    """Return a compact human-readable Football Gravity summary."""

    def render(value: Any) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    lines = [
        f"Football Gravity — {summary['player']} ({summary['team']})",
        f"Source: {summary['data_source_used']}",
        f"Filter: {summary['involvement_filter']}",
        f"Eligible / valid frames: {summary['included_frames']} / {summary['valid_frames']}",
        f"Gravity Score (Raw): {render(summary['gravity_score'])}",
        f"Average Raw / Expected: {render(summary['average_raw_gravity'])} / {render(summary['average_expected_gravity'])}",
        f"Gravity Above Expectation: {render(summary['average_gravity_above_expectation'])}",
        f"Peak Raw Gravity: {render(summary['peak_raw_gravity'])}",
        f"Low-confidence frames: {render(summary['low_confidence_frame_percentage'])}%",
        f"Involvements: {summary['involvement_count']}",
    ]
    if summary["top_5_raw_gravity_moments"]:
        top = summary["top_5_raw_gravity_moments"][0]
        lines.append(
            f"Highest moment: {top['timestamp']} (frame {top['frame']}, Raw Gravity {top['raw_gravity']:.4f})"
        )
    return "\n".join(lines)
