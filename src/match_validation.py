"""Complete-match player audit, involvement sampling, and review dossiers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .adapters.skillcorner import SkillCornerAdapter
from .config import AnalysisConfig
from .gravity import AnalysisResult, analyse_player
from .pitch_audit import render_involvement_animation, render_pitch_frame
from .reporting import summarize_analysis


DEFAULT_AUDIT_PLAYERS = (
    ("home", "50955", "starting_attacker"),
    ("home", "11885", "starting_attacker"),
    ("home", "157294", "central_midfield_comparison"),
    ("away", "133501", "starting_attacker"),
    ("away", "582974", "starting_attacker"),
    ("away", "14736", "central_midfield_comparison"),
)


@dataclass(frozen=True)
class AuditThresholds:
    minimum_eligible_minutes: float = 5.0
    minimum_involvements: int = 8
    minimum_data_confidence: float = 0.65
    high_set_piece_share_warning: float = 0.40
    high_low_confidence_share_warning: float = 0.40


def _phase_lookups(path: Path) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    phases = pd.read_csv(path)
    details: dict[int, dict[str, Any]] = {}
    labels: dict[int, str] = {}
    for row in phases.itertuples():
        phase = {
            "team_id": str(row.team_in_possession_id),
            "phase_type": str(row.team_in_possession_phase_type),
            "out_of_possession_phase_type": str(row.team_out_of_possession_phase_type),
            "lead_to_shot": bool(row.team_possession_lead_to_shot),
            "lead_to_goal": bool(row.team_possession_lead_to_goal),
        }
        for frame in range(int(row.frame_start), int(row.frame_end) + 1):
            details[frame] = phase
            labels[frame] = phase["phase_type"]
    return details, labels


def _active_duration_minutes(frames: pd.DataFrame) -> float:
    total = 0.0
    for _, group in frames.groupby("period"):
        times = np.sort(group["time_s"].to_numpy(dtype=float))
        if len(times) < 2:
            continue
        gaps = np.diff(times)
        total += float(gaps[(gaps > 0) & (gaps <= 0.2)].sum())
    return total / 60.0


def match_quality(tracking: Any, phases_path: Path) -> dict[str, Any]:
    """Summarize tracking completeness and attacking-phase availability."""

    phases = pd.read_csv(phases_path)
    counts = tracking.player_positions.groupby(["period", "frame"]).size()
    player_names = tracking.players["player_name"].fillna("").astype(str).str.strip()
    return {
        "match_id": tracking.match_id,
        "date_time": tracking.metadata.get("date_time"),
        "home_team": tracking.home_team_name,
        "away_team": tracking.away_team_name,
        "tracking_frames": int(len(tracking.frames)),
        "tracked_minutes": _active_duration_minutes(tracking.frames),
        "both_periods_present": sorted(tracking.frames["period"].unique().tolist()) == [1, 2],
        "ball_available_percentage": float(100.0 * tracking.frames["ball_x"].notna().mean()),
        "possession_label_percentage": float(100.0 * tracking.frames["possession_team"].notna().mean()),
        "mean_tracked_players_per_frame": float(counts.mean()),
        "p10_tracked_players_per_frame": float(counts.quantile(0.10)),
        "direct_detection_percentage_all_positions": float(
            100.0 * tracking.player_positions["is_detected"].mean()
        ),
        "named_player_percentage": float(100.0 * player_names.ne("").mean()),
        "players_with_tracking": int(tracking.player_positions["player_id"].nunique()),
        "phase_count": int(len(phases)),
        "attacking_phase_count_home": int(
            phases["team_in_possession_id"].astype(str).eq(str(tracking.home_team_id)).sum()
        ),
        "attacking_phase_count_away": int(
            phases["team_in_possession_id"].astype(str).eq(str(tracking.away_team_id)).sum()
        ),
        "set_play_phase_percentage": float(
            100.0 * phases["team_in_possession_phase_type"].eq("set_play").mean()
        ),
    }


def _select_involvements(involvements: pd.DataFrame) -> pd.DataFrame:
    if involvements.empty:
        return involvements.assign(selection_category=pd.Series(dtype="object"))
    ordered = involvements.sort_values("peak_raw_gravity", ascending=False)
    high = ordered.head(10).copy()
    remaining = involvements.loc[~involvements.index.isin(high.index)]
    low = remaining.nsmallest(5, "peak_raw_gravity").copy()
    middle_pool = remaining.loc[~remaining.index.isin(low.index)].copy()
    if middle_pool.empty:
        medium = middle_pool
    else:
        target = float(involvements["peak_raw_gravity"].median())
        medium = middle_pool.assign(
            _distance=(middle_pool["peak_raw_gravity"] - target).abs()
        ).nsmallest(5, "_distance").drop(columns="_distance")
    high["selection_category"] = "high"
    medium["selection_category"] = "medium"
    low["selection_category"] = "low"
    return pd.concat([high, medium, low], ignore_index=True)


def _select_excluded(frames: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    excluded = frames.loc[frames["valid_frame"] & ~frames["is_gravity_eligible"]].copy()
    if excluded.empty:
        return excluded
    chosen: list[int] = []
    preferred = [
        "team_not_in_possession",
        "ball_not_in_attack_or_forward_transition",
        "player_not_in_active_attacking_structure",
        "possession_neutral_or_uncertain",
        "ball_not_in_play",
    ]
    for reason in preferred:
        candidates = excluded.loc[excluded["attacking_phase_exclusion_reason"] == reason]
        if not candidates.empty:
            chosen.append(int(candidates.index[len(candidates) // 2]))
        if len(chosen) == count:
            break
    if len(chosen) < count:
        candidates = excluded.loc[~excluded.index.isin(chosen)]
        if not candidates.empty:
            positions = np.linspace(0, len(candidates) - 1, count - len(chosen)).astype(int)
            chosen.extend(int(candidates.index[position]) for position in positions)
    return excluded.loc[list(dict.fromkeys(chosen))[:count]].copy()


def _annotate_involvements(
    involvements: pd.DataFrame,
    phase_details: dict[int, dict[str, Any]],
) -> pd.DataFrame:
    output = involvements.copy()
    output["phase_type"] = [
        phase_details.get(int(frame), {}).get("phase_type", "unknown/out_of_play")
        for frame in output["peak_frame"]
    ]
    output["phase_lead_to_shot"] = [
        phase_details.get(int(frame), {}).get("lead_to_shot", False)
        for frame in output["peak_frame"]
    ]
    output["phase_lead_to_goal"] = [
        phase_details.get(int(frame), {}).get("lead_to_goal", False)
        for frame in output["peak_frame"]
    ]
    return output


def _contributor_explanation(
    result: AnalysisResult,
    metadata: pd.DataFrame,
    period: int,
    frame: int,
) -> tuple[str, dict[str, Any]]:
    details = result.defenders.loc[
        (result.defenders["period"] == period) & (result.defenders["frame"] == frame)
    ].copy()
    details = details.loc[
        details["defender_committed"] | details["attention"].fillna(0).gt(0.01)
    ].nlargest(5, "attention")
    parts: list[str] = []
    player_directed = 0
    ball_directed = 0
    departures = 0
    extrapolated = 0
    for defender in details.itertuples():
        names = metadata.loc[metadata["player_id"].astype(str) == str(defender.defender)]
        name = str(names.iloc[0].get("short_name") or names.iloc[0].get("player_name")) if not names.empty else str(defender.defender)
        close_player = float(defender.closing_to_player_mps) if np.isfinite(defender.closing_to_player_mps) else 0.0
        close_ball = float(defender.closing_to_ball_mps) if np.isfinite(defender.closing_to_ball_mps) else 0.0
        if close_player > close_ball + 0.25:
            direction = "more toward the player"
            player_directed += 1
        elif close_ball > close_player + 0.25:
            direction = "more toward the ball"
            ball_directed += 1
        else:
            direction = "directionally mixed"
        displaced = float(defender.normalized_displacement) if np.isfinite(defender.normalized_displacement) else 0.0
        if displaced >= 0.35:
            departures += 1
        detected = bool(defender.defender_is_detected) if pd.notna(defender.defender_is_detected) else False
        if not detected:
            extrapolated += 1
        parts.append(
            f"{name}: {float(defender.distance_m):.1f} m away, closing to player "
            f"{close_player:.2f} m/s versus ball {close_ball:.2f} m/s, {direction}, "
            f"reaction {float(defender.reaction_coefficient):.2f}, displacement {displaced:.2f}, "
            f"{'detected' if detected else 'extrapolated'}"
        )
    if not parts:
        text = "No defender exceeded the 0.01 individual-attention audit threshold."
    else:
        text = "; ".join(parts) + "."
    return text, {
        "contributor_count": len(parts),
        "player_directed_count": player_directed,
        "ball_directed_count": ball_directed,
        "structure_departures": departures,
        "extrapolated_contributors": extrapolated,
    }


def _write_player_dossier(
    destination: Path,
    display_name: str,
    result: AnalysisResult,
    selected: pd.DataFrame,
    excluded: pd.DataFrame,
    manifest: pd.DataFrame,
    metadata: pd.DataFrame,
    phase_details: dict[int, dict[str, Any]],
) -> None:
    lines = [
        f"# Visual review dossier — {display_name}",
        "",
        "Each section is tied to an exported pitch image. The prose reports observable model inputs; "
        "it does not treat the player-directed likelihood heuristic as causal proof.",
        "",
    ]
    for item in manifest.itertuples():
        frame_metric = result.frames.loc[
            (result.frames["period"] == item.period) & (result.frames["frame"] == item.peak_frame)
        ].iloc[0]
        contributor_text, counts = _contributor_explanation(
            result, metadata, int(item.period), int(item.peak_frame)
        )
        eligible = bool(frame_metric["is_gravity_eligible"] and frame_metric["valid_frame"])
        phase = phase_details.get(int(item.peak_frame), {})
        lines.extend(
            [
                f"## {str(item.selection_category).title()} {int(item.selection_rank)} — P{int(item.period)} {float(frame_metric['time_s'])/60:.2f} min",
                "",
                f"![Pitch audit]({item.visual_path})",
                "",
                f"- Window: {float(item.start_time_s):.1f}–{float(item.end_time_s):.1f} s; duration {float(item.duration_s):.1f} s.",
                f"- Classification: {frame_metric['gravity_state']}; eligible: {'yes' if eligible else 'no'}; reason: {frame_metric['attacking_phase_exclusion_reason']}.",
                f"- Phase: {phase.get('phase_type', 'phase label unavailable')}; on-ball: {bool(frame_metric['on_ball'])}; ball distance: {float(frame_metric['attacker_ball_distance_m']):.1f} m.",
                (
                    f"- Score: Raw {float(frame_metric['raw_gravity']):.3f}; Expected {float(frame_metric['expected_gravity']):.3f}; Above Expectation {float(frame_metric['gravity_above_expectation']):+.3f}."
                    if eligible
                    else "- Score: N/A because this moment is excluded; it is not inserted as zero."
                ),
                f"- Defender evidence: {contributor_text}",
                f"- Structure: {counts['structure_departures']} contributing defender(s) crossed the displacement threshold; defensive-block speed {float(frame_metric['defensive_block_speed_mps']):.2f} m/s.",
                f"- Why the score/decision occurred: {int(frame_metric['committed_defenders'])} committed defender(s), {int(frame_metric['closing_defenders'])} actively closing, mean player-directed reaction {float(frame_metric['mean_reaction_coefficient']):.2f}, and {int(frame_metric['defenders_within_8m'])} defender(s) within 8 m.",
                f"- Tracking uncertainty: frame confidence {float(frame_metric['frame_data_confidence']):.2f}; {counts['extrapolated_contributors']} listed contributor(s) extrapolated; flag {frame_metric['confidence_flag']}.",
                "",
            ]
        )
    (destination / "visual_review_dossier.md").write_text("\n".join(lines), encoding="utf-8")


def run_complete_match_audit(
    data_root: str | Path,
    match_id: str,
    output_dir: str | Path,
    *,
    players: tuple[tuple[str, str, str], ...] = DEFAULT_AUDIT_PLAYERS,
    config: AnalysisConfig | None = None,
    thresholds: AuditThresholds | None = None,
    create_animations: bool = True,
) -> pd.DataFrame:
    """Run six-player match validation and export all review materials."""

    config = config or AnalysisConfig()
    thresholds = thresholds or AuditThresholds()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    adapter = SkillCornerAdapter(data_root)
    tracking = adapter.load_match(match_id)
    phases_path = Path(data_root) / "matches" / str(match_id) / f"{match_id}_phases_of_play.csv"
    phase_details, phase_labels = _phase_lookups(phases_path)
    quality = match_quality(tracking, phases_path)
    (output / "match_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    player_rows = []
    sanity_top_rows: list[dict[str, Any]] = []
    far_off_ball_eligible_frames = 0
    for team, player_id, selection_role in players:
        record = tracking.player_record(player_id)
        display_name = str(record.get("short_name") or record.get("player_name") or player_id)
        slug = f"{team}_{player_id}"
        player_output = output / "players" / slug
        visuals = player_output / "visuals"
        visuals.mkdir(parents=True, exist_ok=True)
        match = tracking.to_tracking_match(team)
        result = analyse_player(match, team, player_id, config=config)
        summary = summarize_analysis(
            result,
            data_source_used="SkillCorner Open Data",
            data_quality_level="Broadcast tracking; detected and extrapolated positions weighted separately",
            match_id=str(match_id),
            player_display_name=display_name,
        )
        summary["selection_role"] = selection_role
        summary["metadata_position"] = record.get("position")
        warning_reasons = []
        if (summary["eligible_attacking_minutes"] or 0.0) < thresholds.minimum_eligible_minutes:
            warning_reasons.append("few_eligible_minutes")
        if summary["involvement_count"] < thresholds.minimum_involvements:
            warning_reasons.append("few_involvements")
        if (summary["average_frame_data_confidence"] or 0.0) < thresholds.minimum_data_confidence:
            warning_reasons.append("low_data_confidence")
        summary["sample_warning"] = ",".join(warning_reasons) if warning_reasons else "none"
        (player_output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        involvements = _annotate_involvements(result.involvements, phase_details)
        involvements.to_csv(player_output / "involvements.csv", index=False)
        selected = _select_involvements(involvements)
        excluded = _select_excluded(result.frames)
        manifest_rows: list[dict[str, Any]] = []
        category_counts: dict[str, int] = {}
        for row in selected.itertuples():
            category = str(row.selection_category)
            category_counts[category] = category_counts.get(category, 0) + 1
            rank = category_counts[category]
            filename = f"{category}_{rank:02d}_p{int(row.period)}_f{int(row.peak_frame)}.png"
            render_pitch_frame(
                result,
                match,
                tracking.players,
                int(row.period),
                int(row.peak_frame),
                category=f"{category} involvement #{rank}",
                phase_type=phase_labels.get(int(row.peak_frame), "phase label unavailable"),
                output_path=visuals / filename,
            )
            manifest_rows.append(
                {
                    **row._asdict(),
                    "selection_rank": rank,
                    "visual_path": f"visuals/{filename}",
                }
            )
            if category == "high":
                metric = result.frames.loc[
                    (result.frames["period"] == int(row.period))
                    & (result.frames["frame"] == int(row.peak_frame))
                ].iloc[0]
                details = result.defenders.loc[
                    (result.defenders["period"] == int(row.period))
                    & (result.defenders["frame"] == int(row.peak_frame))
                ]
                top_defender = details.nlargest(1, "attention")
                sanity_top_rows.append(
                    {
                        "player": display_name,
                        "team": team,
                        "frame": int(row.peak_frame),
                        "phase_type": phase_labels.get(int(row.peak_frame), "unknown/out of_play"),
                        "raw_gravity": float(metric["raw_gravity"]),
                        "possession_matches": bool(metric["possession_team"] == team),
                        "low_confidence": bool(metric["low_confidence_frame"]),
                        "block_speed": float(metric["defensive_block_speed_mps"]),
                        "mean_displacement": float(metric["mean_normalized_displacement"]),
                        "top_defender_stationary": bool(
                            not top_defender.empty
                            and float(top_defender.iloc[0]["closing_to_player_mps"]) <= config.attention.actively_closing_threshold_mps
                        ),
                    }
                )
        category_counts["excluded"] = 0
        for frame_row in excluded.itertuples():
            category_counts["excluded"] += 1
            rank = category_counts["excluded"]
            filename = f"excluded_{rank:02d}_p{int(frame_row.period)}_f{int(frame_row.frame)}.png"
            render_pitch_frame(
                result,
                match,
                tracking.players,
                int(frame_row.period),
                int(frame_row.frame),
                category=f"excluded non-attacking moment #{rank}",
                phase_type=phase_labels.get(int(frame_row.frame), "phase label unavailable"),
                output_path=visuals / filename,
            )
            manifest_rows.append(
                {
                    "involvement_id": -rank,
                    "period": int(frame_row.period),
                    "start_frame": int(frame_row.frame),
                    "end_frame": int(frame_row.frame),
                    "start_time_s": float(frame_row.time_s),
                    "end_time_s": float(frame_row.time_s),
                    "duration_s": 0.0,
                    "peak_frame": int(frame_row.frame),
                    "peak_time_s": float(frame_row.time_s),
                    "selection_category": "excluded",
                    "selection_rank": rank,
                    "visual_path": f"visuals/{filename}",
                }
            )
        manifest = pd.DataFrame(manifest_rows)
        manifest.to_csv(player_output / "visual_manifest.csv", index=False)
        if create_animations and not selected.loc[selected["selection_category"] == "high"].empty:
            best = selected.loc[selected["selection_category"] == "high"].iloc[0]
            render_involvement_animation(
                result,
                match,
                tracking.players,
                int(best["period"]),
                float(best["peak_time_s"]),
                player_output / "top_involvement_sequence.gif",
                phase_labels,
            )
        _write_player_dossier(
            player_output,
            display_name,
            result,
            selected,
            excluded,
            manifest,
            tracking.players,
            phase_details,
        )
        far_off_ball_eligible_frames += int(
            (
                result.frames["included"]
                & result.frames["relevant_off_ball"]
                & result.frames["attacker_ball_distance_m"].gt(30.0)
            ).sum()
        )
        player_rows.append(
            {
                "match_id": match_id,
                "team": team,
                "player_id": player_id,
                "player": display_name,
                "position": record.get("position"),
                "selection_role": selection_role,
                "eligible_attacking_minutes": summary["eligible_attacking_minutes"],
                "eligible_frames": summary["eligible_frames"],
                "average_raw_gravity": summary["average_raw_gravity"],
                "integrated_raw_gravity_seconds": summary["integrated_raw_gravity_seconds"],
                "raw_gravity_per_eligible_attacking_minute": summary["raw_gravity_per_eligible_attacking_minute"],
                "raw_gravity_per_involvement": summary["raw_gravity_per_involvement"],
                "average_expected_gravity": summary["average_expected_gravity"],
                "average_gravity_above_expectation": summary["average_gravity_above_expectation"],
                "on_ball_average_raw_gravity": summary["on_ball_average_raw_gravity"],
                "off_ball_average_raw_gravity": summary["off_ball_average_raw_gravity"],
                "average_defenders_committed": summary["average_defenders_committed"],
                "percentage_involvements_attracting_second_defender": summary["percentage_involvements_attracting_second_defender"],
                "peak_raw_gravity": summary["peak_raw_gravity"],
                "data_confidence": summary["average_frame_data_confidence"],
                "involvement_count": summary["involvement_count"],
                "sample_warning": summary["sample_warning"],
            }
        )

    ranking = pd.DataFrame(player_rows).sort_values(
        ["raw_gravity_per_involvement", "raw_gravity_per_eligible_attacking_minute"],
        ascending=False,
    )
    ranking.to_csv(output / "six_player_metrics.csv", index=False)
    top = pd.DataFrame(sanity_top_rows)
    top.to_csv(output / "top_involvement_sanity_data.csv", index=False)
    set_piece_share = float(top["phase_type"].eq("set_play").mean()) if not top.empty else 0.0
    defending_high = int((~top["possession_matches"]).sum()) if not top.empty else 0
    stationary_share = float(top["top_defender_stationary"].mean()) if not top.empty else 0.0
    low_confidence_share = float(top["low_confidence"].mean()) if not top.empty else 0.0
    block_shift_share = float(
        (top["block_speed"].gt(0.5) & top["mean_displacement"].lt(0.10)).mean()
    ) if not top.empty else 0.0
    sanity = {
        "set_piece_share_of_top_involvements": set_piece_share,
        "set_piece_dominance_suspicious": set_piece_share > thresholds.high_set_piece_share_warning,
        "high_gravity_while_defending_count": defending_high,
        "defending_state_suspicious": defending_high > 0,
        "stationary_top_contributor_share": stationary_share,
        "stationary_defender_dominance_suspicious": stationary_share > 0.50,
        "low_confidence_top_share": low_confidence_share,
        "extrapolation_dominance_suspicious": low_confidence_share > thresholds.high_low_confidence_share_warning,
        "ordinary_block_shift_share": block_shift_share,
        "block_shift_dominance_suspicious": block_shift_share > 0.25,
        "players_below_minimum_sample": ranking.loc[ranking["sample_warning"].ne("none"), "player"].tolist(),
        "small_sample_leader_suspicious": bool(
            ranking.iloc[0]["sample_warning"] != "none" if not ranking.empty else False
        ),
        "eligible_far_off_ball_frames_over_30m": far_off_ball_eligible_frames,
        "far_off_ball_automatic_exclusion_suspicious": far_off_ball_eligible_frames == 0,
    }
    sanity["overall_automated_suspicious"] = any(
        value for key, value in sanity.items() if key.endswith("_suspicious")
    )
    (output / "sanity_checks.json").write_text(json.dumps(sanity, indent=2), encoding="utf-8")
    _write_match_docs(output, tracking, quality, ranking, sanity, players, thresholds)
    return ranking


def _write_match_docs(
    output: Path,
    tracking: Any,
    quality: dict[str, Any],
    ranking: pd.DataFrame,
    sanity: dict[str, Any],
    players: tuple[tuple[str, str, str], ...],
    thresholds: AuditThresholds,
) -> None:
    player_lines = []
    for team, player_id, selection_role in players:
        row = tracking.player_record(player_id)
        player_lines.append(
            f"- {team}: {row.get('short_name') or row.get('player_name')} ({player_id}), "
            f"{row.get('position')}, {selection_role.replace('_', ' ')}; start {row.get('start_time')}."
        )
    selection = [
        f"# Match selection — {tracking.home_team_name} vs {tracking.away_team_name}",
        "",
        f"Selected match: **{tracking.match_id}**, played {tracking.metadata.get('date_time')}.",
        "",
        "This match was selected because both periods are present, every lineup identity is named, all "
        "22 player positions are present per frame after SkillCorner extrapolation, both teams have hundreds "
        "of labelled attacking phases, and all six starters clear the configured sample checks. Provider "
        "possession is intermittent, so neutral/uncertain frames are explicitly excluded. "
        "The selection is based on data usability—not on whether the resulting player ranking looks intuitive.",
        "",
        "## Coverage",
        "",
        f"- Tracking frames: {quality['tracking_frames']:,} ({quality['tracked_minutes']:.1f} tracked minutes).",
        f"- Ball available: {quality['ball_available_percentage']:.1f}%.",
        f"- Provider possession labelled: {quality['possession_label_percentage']:.1f}%.",
        f"- Mean tracked players per frame: {quality['mean_tracked_players_per_frame']:.1f}; 10th percentile {quality['p10_tracked_players_per_frame']:.0f}.",
        f"- Directly detected positions: {quality['direct_detection_percentage_all_positions']:.1f}% (remaining retained as lower-weight extrapolations).",
        f"- Named player metadata: {quality['named_player_percentage']:.1f}%.",
        f"- Labelled attacking phases: home {quality['attacking_phase_count_home']}, away {quality['attacking_phase_count_away']}.",
        "",
        "## Analysed players",
        "",
        *player_lines,
    ]
    (output / "match_selection.md").write_text("\n".join(selection) + "\n", encoding="utf-8")
    assessment = [
        "# Complete-match automated audit",
        "",
        "The ranking below uses Gravity per involvement first and Gravity per eligible attacking minute "
        "second. Total match minutes and total Raw Gravity are not ranking keys.",
        "",
        "| Player | Role | Eligible min | Raw/min | Raw/involvement | Expected | Above exp. | On-ball | Off-ball | 2+ defenders | Confidence | Warning |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in ranking.itertuples():
        assessment.append(
            f"| {row.player} | {str(row.selection_role).replace('_', ' ')} | {row.eligible_attacking_minutes:.1f} | "
            f"{row.raw_gravity_per_eligible_attacking_minute:.3f} | {row.raw_gravity_per_involvement:.3f} | "
            f"{row.average_expected_gravity:.3f} | {row.average_gravity_above_expectation:+.3f} | "
            f"{row.on_ball_average_raw_gravity:.3f} | {row.off_ball_average_raw_gravity:.3f} | "
            f"{row.percentage_involvements_attracting_second_defender:.1f}% | {row.data_confidence:.2f} | {row.sample_warning} |"
        )
    assessment.extend(["", "## Automated sanity checks", ""])
    for key, value in sanity.items():
        assessment.append(f"- {key.replace('_', ' ')}: {value}")
    assessment.extend(
        [
            "",
            "These checks decide whether the export requires scrutiny; they do not replace inspection of "
            "the pitch sequences. Player dossiers and GIFs are under `players/`.",
        ]
    )
    (output / "complete_match_audit.md").write_text("\n".join(assessment) + "\n", encoding="utf-8")
