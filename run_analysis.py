#!/usr/bin/env python3
"""Command-line entry point for Football Gravity."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.config import AnalysisConfig
from src.adapters import SkillCornerAdapter
from src.data_loader import load_match
from src.expected_attention import LearnedExpectedGravityModel
from src.gravity import analyse_player
from src.match_request import MatchResolutionError, analyse_match
from src.reporting import console_summary, write_analysis_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve a local match and calculate interpretable Football Gravity."
    )
    player = parser.add_mutually_exclusive_group(required=True)
    player.add_argument("--player", help="Player name, alias, or tracking ID")
    player.add_argument("--player-id", help="Provider player ID (recommended for SkillCorner)")
    parser.add_argument(
        "--team",
        help="Team name or home/away; inferred from SkillCorner metadata when omitted",
    )
    parser.add_argument("--output", default="outputs/analysis", help="Output directory")
    parser.add_argument(
        "--demo-media",
        action="store_true",
        help="For SkillCorner data, export a detailed peak pitch image and short GIF",
    )
    parser.add_argument(
        "--compact-output",
        action="store_true",
        help="Skip the very large per-defender CSV while retaining frame and involvement data",
    )

    source = parser.add_argument_group("match and data source")
    source.add_argument("--home", help="Direct home tracking CSV")
    source.add_argument("--away", help="Direct away tracking CSV")
    source.add_argument("--match-id", help="Local catalogue match ID")
    source.add_argument(
        "--provider",
        default="auto",
        choices=("auto", "skillcorner", "catalogue"),
        help="Data adapter; auto prefers a local SkillCorner match",
    )
    source.add_argument(
        "--skillcorner-root",
        default="data/skillcorner",
        help="SkillCorner Open Data root containing matches/<match_id>",
    )
    source.add_argument("--opponent")
    source.add_argument("--match-date", help="YYYY-MM-DD")
    source.add_argument("--competition")
    source.add_argument("--season")
    source.add_argument("--catalogue", default="data/catalogue.csv")
    source.add_argument("--data-path", help="Directory containing a legal paired tracking source")
    source.add_argument("--video-path", help="User-provided legal match video (future adapter)")
    source.add_argument("--timestamps-path", help="User-provided timestamps/observations (future adapter)")

    parser.add_argument(
        "--filter",
        default="attacking-phase",
        choices=(
            "attacking-phase",
            "on-ball",
            "attacking-half",
            "near-ball",
            "every",
        ),
        help="Frames to report; attacking-phase is the product default",
    )
    parser.add_argument(
        "--coordinates", default="auto", choices=("auto", "normalized", "metres")
    )
    parser.add_argument("--pitch-length", type=float, default=105.0)
    parser.add_argument("--pitch-width", type=float, default=68.0)
    parser.add_argument("--sigma", type=float, default=5.0)
    parser.add_argument("--alpha", type=float, default=0.18)
    parser.add_argument("--beta", type=float, default=0.50)
    parser.add_argument("--smoothing-window", type=int, default=5)
    parser.add_argument("--max-speed", type=float, default=12.0)
    parser.add_argument("--max-acceleration", type=float, default=15.0)
    parser.add_argument(
        "--radii",
        default="3,5,8,12",
        help="Comma-separated defensive proximity radii in metres",
    )
    parser.add_argument(
        "--extrapolated-weight",
        type=float,
        default=0.65,
        help="Reliability weight for extrapolated positions from 0 to 1",
    )
    parser.add_argument("--minimum-confidence", type=float, default=0.70)
    parser.add_argument("--minimum-direct-detection-pct", type=float, default=50.0)
    parser.add_argument("--maximum-missing-defender-fraction", type=float, default=0.30)
    parser.add_argument(
        "--attacking-half-start",
        type=float,
        default=0.50,
        help="Pitch-length fraction where an established attacking position begins",
    )
    parser.add_argument("--transition-window", type=float, default=8.0)
    parser.add_argument("--transition-min-progress", type=float, default=5.0)
    parser.add_argument("--transition-forward-speed", type=float, default=1.5)
    parser.add_argument("--active-zone-distance", type=float, default=25.0)
    parser.add_argument("--defender-attachment-radius", type=float, default=12.0)
    parser.add_argument("--advanced-lane-backtrack", type=float, default=15.0)
    parser.add_argument("--on-ball-distance", type=float, default=1.5)
    parser.add_argument("--near-ball-distance", type=float, default=8.0)
    parser.add_argument(
        "--expected-model",
        default="rule",
        choices=("rule", "ridge", "random-forest", "gradient-boosting"),
    )
    parser.add_argument(
        "--training-frames",
        help="Multi-player context/frame CSV required for a learned expected baseline",
    )
    return parser


def configuration_from_args(args: argparse.Namespace) -> AnalysisConfig:
    config = AnalysisConfig()
    radii = tuple(sorted({float(value) for value in args.radii.split(",") if value.strip()}))
    if not radii or any(radius <= 0 for radius in radii):
        raise ValueError("--radii must contain positive comma-separated distances")
    if not 0.0 <= args.extrapolated_weight <= 1.0:
        raise ValueError("--extrapolated-weight must be between 0 and 1")
    if not 0.0 < args.attacking_half_start < 1.0:
        raise ValueError("--attacking-half-start must be between 0 and 1")
    if args.transition_window <= 0 or args.transition_min_progress < 0:
        raise ValueError("transition window must be positive and progress non-negative")
    if args.active_zone_distance <= 0 or args.defender_attachment_radius <= 0:
        raise ValueError("active-zone and defender-attachment distances must be positive")
    normalized = {"auto": None, "normalized": True, "metres": False}[
        args.coordinates
    ]
    return replace(
        config,
        pitch=replace(
            config.pitch,
            length_m=args.pitch_length,
            width_m=args.pitch_width,
            normalized_coordinates=normalized,
        ),
        velocity=replace(
            config.velocity,
            smoothing_window=args.smoothing_window,
            max_speed_mps=args.max_speed,
            max_acceleration_mps2=args.max_acceleration,
        ),
        attention=replace(
            config.attention,
            sigma_m=args.sigma,
            alpha=args.alpha,
            beta=args.beta,
            nearby_distances_m=radii,
        ),
        involvement=replace(
            config.involvement,
            on_ball_distance_m=args.on_ball_distance,
            near_ball_distance_m=args.near_ball_distance,
        ),
        data_confidence=replace(
            config.data_confidence,
            extrapolated_position_weight=args.extrapolated_weight,
            minimum_high_confidence_score=args.minimum_confidence,
            minimum_direct_detection_percentage=args.minimum_direct_detection_pct,
            maximum_missing_defender_fraction=args.maximum_missing_defender_fraction,
            relevant_defender_radius_m=max(radii),
        ),
        attacking_phase=replace(
            config.attacking_phase,
            attacking_half_start_fraction=args.attacking_half_start,
            transition_window_s=args.transition_window,
            transition_min_progress_m=args.transition_min_progress,
            transition_forward_speed_mps=args.transition_forward_speed,
            active_zone_distance_m=args.active_zone_distance,
            defender_attachment_radius_m=args.defender_attachment_radius,
            advanced_lane_backtrack_m=args.advanced_lane_backtrack,
        ),
    )


def _expected_model(
    args: argparse.Namespace, target_player: str
) -> LearnedExpectedGravityModel | None:
    if args.expected_model == "rule":
        return None
    if not args.training_frames:
        raise ValueError("--training-frames is required with a learned expected model")
    model_type = args.expected_model.replace("-", "_")
    training = pd.read_csv(args.training_frames)
    return LearnedExpectedGravityModel(model_type=model_type).fit(
        training, target_player=target_player
    )


def _skillcorner_match_available(root: str | Path, match_id: str | None) -> bool:
    if not match_id:
        return False
    base = Path(root).expanduser()
    candidates = (
        base / str(match_id),
        base / "matches" / str(match_id),
        base / "data" / "matches" / str(match_id),
    )
    return any(
        (directory / f"{match_id}_match.json").exists()
        and (directory / f"{match_id}_tracking_extrapolated.jsonl").exists()
        for directory in candidates
    )


def main() -> int:
    args = build_parser().parse_args()
    requested_player = str(args.player_id or args.player)
    config = configuration_from_args(args)
    expected_model = _expected_model(args, requested_player)
    match_id: str | None = args.match_id
    player_display_name = requested_player
    skillcorner_demo_context = None

    if args.home or args.away:
        if not args.home or not args.away:
            raise SystemExit("Both --home and --away are required for direct CSV mode.")
        if not args.team or args.team.casefold() not in {"home", "away"}:
            raise SystemExit("Direct CSV mode requires --team home or --team away.")
        match = load_match(args.home, args.away, args.team, config.pitch)
        result = analyse_player(
            match,
            args.team,
            requested_player,
            config,
            args.filter,
            expected_model,
        )
        data_source = "Tier 1 — direct continuous tracking CSVs"
        quality = "Full-frame coordinates; source accuracy not independently verified"
        pitch_length_m = match.pitch_length_m
        pitch_width_m = match.pitch_width_m
    elif args.provider == "skillcorner" or (
        args.provider == "auto"
        and _skillcorner_match_available(args.skillcorner_root, args.match_id)
    ):
        if not args.match_id:
            raise SystemExit("SkillCorner mode requires --match-id.")
        try:
            internal = SkillCornerAdapter(args.skillcorner_root).load_match(args.match_id)
            player_record = internal.resolve_player(requested_player)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"SkillCorner data unavailable: {exc}") from exc
        team_group = str(player_record["team_group"])
        if args.team:
            accepted_team_names = {
                team_group.casefold(),
                (internal.home_team_name if team_group == "home" else internal.away_team_name).casefold(),
            }
            if args.team.casefold() not in accepted_team_names:
                raise SystemExit(
                    f"Player {player_record['player_id']} belongs to {team_group} "
                    f"({internal.home_team_name if team_group == 'home' else internal.away_team_name}), "
                    f"not {args.team}."
                )
        match = internal.to_tracking_match(team_group)
        skillcorner_demo_context = (internal, match)
        player_id = str(player_record["player_id"])
        result = analyse_player(
            match,
            team_group,
            player_id,
            config,
            args.filter,
            expected_model,
        )
        player_display_name = str(
            player_record.get("short_name")
            or player_record.get("player_name")
            or player_id
        )
        data_source = "Tier 1 — SkillCorner Open Data broadcast tracking"
        quality = (
            "10 Hz broadcast-derived coordinates; detected and extrapolated positions "
            f"retained separately (extrapolated weight {args.extrapolated_weight:.2f})"
        )
        pitch_length_m = internal.pitch_length_m
        pitch_width_m = internal.pitch_width_m
    else:
        if not args.team:
            raise SystemExit("Catalogue mode requires --team.")
        try:
            resolved = analyse_match(
                player_name=requested_player,
                team=args.team,
                opponent=args.opponent,
                match_date=args.match_date,
                competition=args.competition,
                season=args.season,
                match_id=args.match_id,
                data_path=args.data_path,
                video_path=args.video_path,
                timestamps_path=args.timestamps_path,
                catalogue_path=args.catalogue,
                config=config,
                involvement_filter=args.filter,
                expected_model=expected_model,
            )
        except MatchResolutionError as exc:
            raise SystemExit(f"Data unavailable: {exc}") from exc
        result = resolved.result
        match_id = resolved.resolved_match.match_id
        data_source = resolved.data_source_used
        quality = resolved.data_quality_level
        pitch_length_m = config.pitch.length_m
        pitch_width_m = config.pitch.width_m

    _, _, summary_path, summary = write_analysis_outputs(
        result,
        args.output,
        config,
        data_source,
        quality,
        match_id,
        player_display_name,
        include_defender_details=not args.compact_output,
    )
    try:
        from src.visualisation import create_visualisations
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        plots = []
        print(
            "Optional diagnostic charts skipped because Matplotlib is unavailable. "
            "Install requirements.txt to enable them."
        )
    else:
        plots = create_visualisations(
            result, args.output, pitch_length_m, pitch_width_m
        )
    demo_media: list[Path] = []
    if args.demo_media:
        if skillcorner_demo_context is None:
            print("Demo pitch media is currently supported for SkillCorner input only.")
        elif result.involvements.empty:
            print("Demo pitch media skipped because no qualifying involvement was found.")
        else:
            from src.pitch_audit import (
                render_involvement_animation,
                render_pitch_frame,
            )

            internal, skillcorner_match = skillcorner_demo_context
            peak = result.involvements.nlargest(1, "peak_raw_gravity").iloc[0]
            output_dir = Path(args.output)
            snapshot_path = output_dir / "demo_pitch_snapshot.png"
            animation_path = output_dir / "demo_sequence.gif"
            render_pitch_frame(
                result,
                skillcorner_match,
                internal.players,
                int(peak["period"]),
                int(peak["peak_frame"]),
                category="official demo peak",
                phase_type="eligible attacking involvement",
                output_path=snapshot_path,
            )
            render_involvement_animation(
                result,
                skillcorner_match,
                internal.players,
                int(peak["period"]),
                float(peak["peak_time_s"]),
                animation_path,
            )
            demo_media.extend((snapshot_path, animation_path))
    print(console_summary(summary))
    print(f"Report: {(Path(args.output) / 'report.md').resolve()}")
    print(f"Summary: {summary_path.resolve()}")
    print(f"Plots written: {len(plots)}")
    if demo_media:
        print("Demo media: " + ", ".join(str(path.resolve()) for path in demo_media))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
