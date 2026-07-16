"""Parameter sensitivity and extreme-player visual exports for calibration."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .adapters.skillcorner import SkillCornerAdapter
from .config import AnalysisConfig
from .gravity import analyse_player
from .match_validation import _contributor_explanation, _phase_lookups
from .pitch_audit import render_pitch_frame
from .reporting import summarize_analysis
from .simple_charts import horizontal_bars


def _variants(base: AnalysisConfig) -> dict[str, AnalysisConfig]:
    return {
        "proximity_sigma_plus_10pct": replace(
            base, attention=replace(base.attention, sigma_m=base.attention.sigma_m * 1.10)
        ),
        "closing_velocity_weight_plus_20pct": replace(
            base, attention=replace(base.attention, alpha=base.attention.alpha * 1.20)
        ),
        "displacement_multiplier_plus_20pct": replace(
            base, attention=replace(base.attention, beta=base.attention.beta * 1.20)
        ),
        "player_directed_reaction_plus_20pct": replace(
            base,
            reaction=replace(
                base.reaction,
                player_vs_ball_weight=base.reaction.player_vs_ball_weight * 1.20,
            ),
        ),
        "extrapolated_weight_0_80": replace(
            base,
            data_confidence=replace(
                base.data_confidence, extrapolated_position_weight=0.80
            ),
        ),
        "radius_thresholds_plus_1m": replace(
            base,
            attention=replace(base.attention, nearby_distances_m=(4.0, 6.0, 9.0, 13.0)),
            attacking_phase=replace(
                base.attacking_phase, defender_attachment_radius_m=13.0
            ),
            data_confidence=replace(
                base.data_confidence, relevant_defender_radius_m=13.0
            ),
        ),
        "active_zone_plus_10pct": replace(
            base,
            attacking_phase=replace(
                base.attacking_phase,
                active_zone_distance_m=base.attacking_phase.active_zone_distance_m * 1.10,
            ),
        ),
    }


def _sensitivity_sample(ranking: pd.DataFrame, count: int = 6) -> pd.DataFrame:
    if len(ranking) <= count:
        return ranking.copy()
    buckets = np.array_split(ranking.sort_values("rank"), count)
    used_matches: set[str] = set()
    selected = []
    for bucket in buckets:
        fresh = bucket.loc[~bucket["match_id"].astype(str).isin(used_matches)]
        row = (fresh if not fresh.empty else bucket).iloc[len(fresh if not fresh.empty else bucket) // 2]
        selected.append(row)
        used_matches.add(str(row["match_id"]))
    return pd.DataFrame(selected)


def run_parameter_sensitivity(
    data_root: str | Path,
    ranking: pd.DataFrame,
    output_dir: str | Path,
    *,
    sample_count: int = 6,
    base_config: AnalysisConfig | None = None,
) -> pd.DataFrame:
    """Rerun a rank-stratified, multi-match sample under seven small changes."""

    base_config = base_config or AnalysisConfig()
    variants = {"baseline": base_config, **_variants(base_config)}
    selected = _sensitivity_sample(ranking, sample_count)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    adapter = SkillCornerAdapter(data_root)
    rows: list[dict[str, Any]] = []
    for match_id, group in selected.groupby(selected["match_id"].astype(str)):
        print(f"sensitivity: loading match {match_id}", flush=True)
        tracking = adapter.load_match(str(match_id))
        matches = {team: tracking.to_tracking_match(team) for team in group["team"].unique()}
        for player in group.itertuples():
            baseline_top: set[int] | None = None
            for variant_name, config in variants.items():
                result = analyse_player(matches[player.team], player.team, str(player.player_id), config=config)
                summary = summarize_analysis(result)
                top = set(
                    result.frames.loc[result.frames["included"]]
                    .nlargest(20, "raw_gravity")["frame"]
                    .astype(int)
                    .tolist()
                )
                if baseline_top is None:
                    baseline_top = top
                overlap = len(top & baseline_top) / max(1, len(top | baseline_top))
                rows.append(
                    {
                        "match_id": str(match_id),
                        "team": player.team,
                        "player_id": str(player.player_id),
                        "player": player.player,
                        "variant": variant_name,
                        "raw_gravity_per_involvement": summary["raw_gravity_per_involvement"],
                        "raw_gravity_per_eligible_attacking_minute": summary["raw_gravity_per_eligible_attacking_minute"],
                        "top_timestamp_jaccard_vs_baseline": overlap,
                    }
                )
    details = pd.DataFrame(rows)
    details.to_csv(output / "parameter_sensitivity_player_results.csv", index=False)
    pivot = details.pivot(index=["match_id", "team", "player_id"], columns="variant", values="raw_gravity_per_involvement")
    baseline = pivot["baseline"]
    summary_rows = []
    for variant in variants:
        if variant == "baseline":
            continue
        correlation = float(baseline.rank().corr(pivot[variant].rank()))
        pct_change = float(((pivot[variant] - baseline).abs() / baseline.replace(0, np.nan)).mean() * 100.0)
        overlap = float(details.loc[details["variant"] == variant, "top_timestamp_jaccard_vs_baseline"].mean())
        summary_rows.append(
            {
                "variant": variant,
                "spearman_rank_correlation": correlation,
                "mean_absolute_metric_change_percentage": pct_change,
                "mean_top_timestamp_jaccard": overlap,
                "stable": correlation >= 0.80 and overlap >= 0.50,
            }
        )
    sensitivity = pd.DataFrame(summary_rows)
    sensitivity.to_csv(output / "parameter_sensitivity_summary.csv", index=False)
    horizontal_bars(
        sensitivity["variant"].str.replace("_", " ").tolist(),
        sensitivity["spearman_rank_correlation"].tolist(),
        output / "parameter_sensitivity_rank_stability.png",
        "Parameter sensitivity: rank stability",
        "Spearman correlation (1.0 = unchanged ordering)",
    )
    lines = [
        "# Parameter-sensitivity review",
        "",
        f"Sample: {len(selected)} players spanning {selected['match_id'].nunique()} matches and the top, middle, and bottom of the baseline ranking.",
        "",
        "| Variant | Rank correlation | Mean metric change | Top-timestamp Jaccard | Stable |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in sensitivity.itertuples():
        lines.append(
            f"| {row.variant.replace('_', ' ')} | {row.spearman_rank_correlation:.3f} | "
            f"{row.mean_absolute_metric_change_percentage:.1f}% | {row.mean_top_timestamp_jaccard:.3f} | "
            f"{'yes' if row.stable else 'no'} |"
        )
    lines.extend(
        [
            "",
            "The stability flag requires Spearman rank correlation of at least 0.80 and at least 0.50 "
            "mean Jaccard overlap among each player's top 20 frames. A failed variant is evidence for "
            "caution, not a reason to tune toward a preferred player order.",
        ]
    )
    (output / "parameter_sensitivity_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sensitivity


def _extreme_groups(ranking: pd.DataFrame) -> pd.DataFrame:
    top = ranking.head(5).assign(review_group="top")
    bottom = ranking.tail(5).assign(review_group="bottom")
    remaining = ranking.loc[~ranking.index.isin(top.index) & ~ranking.index.isin(bottom.index)]
    if remaining.empty:
        middle = remaining.assign(review_group="middle")
    else:
        midpoint = float(ranking["provisional_gravity_percentile"].median())
        middle = remaining.assign(
            _distance=(remaining["provisional_gravity_percentile"] - midpoint).abs()
        ).nsmallest(5, "_distance").drop(columns="_distance").assign(review_group="middle")
    return pd.concat([top, middle, bottom], ignore_index=True)


def export_extreme_player_examples(
    data_root: str | Path,
    ranking: pd.DataFrame,
    output_dir: str | Path,
    *,
    config: AnalysisConfig | None = None,
) -> pd.DataFrame:
    """Export highest and representative involvements for 15 rank-stratified players."""

    config = config or AnalysisConfig()
    selection = _extreme_groups(ranking)
    output = Path(output_dir)
    visuals = output / "visuals"
    visuals.mkdir(parents=True, exist_ok=True)
    adapter = SkillCornerAdapter(data_root)
    rows = []
    report = [
        "# Extreme-player visual review dossier",
        "",
        "The sample contains the top five, middle five, and bottom five qualifying players. Each player "
        "has a highest-peak and a median-peak involvement export.",
        "",
    ]
    for match_id, group in selection.groupby(selection["match_id"].astype(str)):
        tracking = adapter.load_match(str(match_id))
        phase_details, phase_labels = _phase_lookups(
            Path(data_root) / "matches" / str(match_id) / f"{match_id}_phases_of_play.csv"
        )
        matches = {team: tracking.to_tracking_match(team) for team in group["team"].unique()}
        for player in group.itertuples():
            result = analyse_player(matches[player.team], player.team, str(player.player_id), config=config)
            involvement = result.involvements
            if involvement.empty:
                continue
            highest = involvement.nlargest(1, "peak_raw_gravity").iloc[0]
            median_target = float(involvement["peak_raw_gravity"].median())
            representative = involvement.assign(
                _distance=(involvement["peak_raw_gravity"] - median_target).abs()
            ).nsmallest(1, "_distance").iloc[0]
            report.extend(
                [
                    f"## {str(player.review_group).title()} — {player.player} ({match_id})",
                    "",
                    f"Baseline percentile {player.provisional_gravity_percentile:.1f}; Gravity/involvement {player.raw_gravity_per_involvement:.3f}; eligible attacking minutes {player.eligible_attacking_minutes:.1f}.",
                    "",
                ]
            )
            for label, item in (("highest", highest), ("representative", representative)):
                filename = f"{player.review_group}_{player.player_id}_{label}_p{int(item['period'])}_f{int(item['peak_frame'])}.png"
                render_pitch_frame(
                    result,
                    matches[player.team],
                    tracking.players,
                    int(item["period"]),
                    int(item["peak_frame"]),
                    category=f"{player.review_group} player — {label}",
                    phase_type=phase_labels.get(int(item["peak_frame"]), "phase label unavailable"),
                    output_path=visuals / filename,
                )
                evidence, counts = _contributor_explanation(
                    result,
                    tracking.players,
                    int(item["period"]),
                    int(item["peak_frame"]),
                )
                report.extend(
                    [
                        f"### {label.title()} involvement",
                        "",
                        f"![{label} involvement](visuals/{filename})",
                        "",
                        f"- Peak Raw Gravity {float(item['peak_raw_gravity']):.3f}; mean Raw {float(item['mean_raw_gravity']):.3f}; AUC {float(item['raw_gravity_auc']):.3f}.",
                        f"- Phase {phase_labels.get(int(item['peak_frame']), 'phase label unavailable')}; state {item['involvement_state']}; confidence {float(item['mean_data_confidence']):.2f}.",
                        f"- Evidence: {evidence}",
                        "",
                    ]
                )
                rows.append(
                    {
                        "review_group": player.review_group,
                        "match_id": str(match_id),
                        "team": player.team,
                        "player_id": str(player.player_id),
                        "player": player.player,
                        "example_type": label,
                        "period": int(item["period"]),
                        "peak_frame": int(item["peak_frame"]),
                        "peak_raw_gravity": float(item["peak_raw_gravity"]),
                        "raw_gravity_auc": float(item["raw_gravity_auc"]),
                        "phase_type": phase_labels.get(int(item["peak_frame"]), "phase label unavailable"),
                        "visual": f"visuals/{filename}",
                    }
                )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(output / "extreme_examples_manifest.csv", index=False)
    (output / "extreme_player_review.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return manifest
