"""Contract and confidence tests for the SkillCorner Open Data adapter."""

from __future__ import annotations

import json

import numpy as np

from src.adapters import SkillCornerAdapter
from src.config import (
    AnalysisConfig,
    AttentionConfig,
    DataConfidenceConfig,
    VelocityConfig,
)
from src.gravity import analyse_player
from src.reporting import summarize_analysis


def _write_match(
    tmp_path,
    *,
    defender_detected: bool = False,
    possession_groups: list[str | None] | None = None,
):
    match_id = "123"
    directory = tmp_path / "matches" / match_id
    directory.mkdir(parents=True)
    metadata = {
        "pitch_length": 105,
        "pitch_width": 68,
        "date_time": "2025-01-01T00:00:00Z",
        "home_team": {"id": 10, "name": "Home FC"},
        "away_team": {"id": 20, "name": "Away FC"},
        "home_team_side": ["left_to_right", "right_to_left"],
        "match_periods": [],
        "players": [
            {
                "id": 100,
                "team_id": 10,
                "first_name": "Ada",
                "last_name": "Forward",
                "short_name": "A. Forward",
                "number": 9,
                "player_role": {"name": "Forward", "position_group": "Forward", "acronym": "FW"},
            },
            {
                "id": 200,
                "team_id": 20,
                "first_name": "Dee",
                "last_name": "Fender",
                "short_name": "D. Fender",
                "number": 4,
                "player_role": {"name": "Defender", "position_group": "Defender", "acronym": "DF"},
            },
        ],
    }
    (directory / "123_match.json").write_text(json.dumps(metadata), encoding="utf-8")
    records = []
    for index in range(6):
        group = (
            possession_groups[index]
            if possession_groups is not None
            else "home team"
        )
        possessing_player = 100 if group == "home team" else 200 if group == "away team" else None
        records.append(
            {
                "frame": 1000 + index,
                "timestamp": f"00:00:00.{index}0",
                "period": 1,
                "ball_data": {"x": 0.0, "y": 0.0, "is_detected": True},
                "possession": {"group": group, "player_id": possessing_player},
                "image_corners_projection": None,
                "player_data": [
                    {"player_id": 100, "x": 0.0, "y": 0.0, "is_detected": True},
                    {
                        "player_id": 200,
                        "x": 6.0 - 0.1 * index,
                        "y": 0.0,
                        "is_detected": defender_detected,
                    },
                ],
            }
        )
    (directory / "123_tracking_extrapolated.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    return tmp_path


def test_adapter_uses_real_keys_and_preserves_detection_and_possession(tmp_path) -> None:
    internal = SkillCornerAdapter(_write_match(tmp_path)).load_match("123")
    assert list(internal.frames.columns) == [
        "frame",
        "timestamp",
        "time_s",
        "period",
        "ball_x",
        "ball_y",
        "ball_state",
        "ball_is_detected",
        "possession_team",
        "possessing_player_id",
    ]
    assert internal.resolve_player("A. Forward")["player_id"] == "100"
    assert internal.resolve_player("200")["team_group"] == "away"
    assert internal.frames.iloc[0]["possession_team"] == "home"
    assert internal.frames.iloc[0]["possessing_player_id"] == "100"
    assert internal.player_positions.loc[
        internal.player_positions["player_id"] == "200", "is_detected"
    ].eq(False).all()
    np.testing.assert_allclose(
        internal.frames.iloc[0][["ball_x", "ball_y"]].to_numpy(dtype=float),
        [52.5, 34.0],
    )


def test_period_direction_is_standardized_for_selected_team(tmp_path) -> None:
    internal = SkillCornerAdapter(_write_match(tmp_path)).load_match("123")
    oriented = internal.to_tracking_match("away")
    # Home attacks left-to-right in period one, so away coordinates are rotated.
    np.testing.assert_allclose(
        oriented.away.iloc[0][["200_x", "200_y"]].to_numpy(dtype=float),
        [46.5, 34.0],
    )
    assert oriented.flipped_periods == (1,)
    assert "200_is_detected" in oriented.away


def test_extrapolated_positions_are_retained_weighted_and_flagged(tmp_path) -> None:
    internal = SkillCornerAdapter(_write_match(tmp_path)).load_match("123")
    config = AnalysisConfig(
        velocity=VelocityConfig(smoothing_window=1, acceleration_smoothing_window=1),
        attention=AttentionConfig(nearby_distances_m=(5.0,)),
        data_confidence=DataConfidenceConfig(
            extrapolated_position_weight=0.5,
            minimum_high_confidence_score=0.0,
            minimum_direct_detection_percentage=75.0,
            maximum_missing_defender_fraction=1.0,
        ),
    )
    result = analyse_player(internal.to_tracking_match("home"), "home", "100", config)
    detail = result.defenders.loc[result.defenders["attention_unweighted"] > 0]
    assert not detail.empty
    assert "within_5m" in detail
    assert "within_8m" in detail  # Expected Gravity's density anchor.
    assert (detail["attention"] < detail["attention_unweighted"]).all()
    assert result.frames.loc[result.frames["valid_frame"], "low_confidence_frame"].all()
    assert set(result.frames.loc[result.frames["valid_frame"], "confidence_flag"]) == {
        "too_many_extrapolated_positions"
    }


def test_excluded_defending_frames_are_not_scored_or_averaged(tmp_path) -> None:
    internal = SkillCornerAdapter(
        _write_match(
            tmp_path,
            defender_detected=True,
            possession_groups=[
                "away team",
                "away team",
                "away team",
                "home team",
                "home team",
                "home team",
            ],
        )
    ).load_match("123")
    result = analyse_player(internal.to_tracking_match("home"), "home", "100")
    defending = result.frames["possession_team"].eq("away")
    assert defending.any()
    assert result.frames.loc[defending, "raw_gravity"].isna().all()
    assert result.frames.loc[defending, "expected_gravity"].isna().all()
    assert result.frames.loc[defending, "gravity_above_expectation"].isna().all()
    summary = summarize_analysis(result)
    assert np.isclose(
        summary["gravity_score"],
        result.frames.loc[result.frames["included"], "raw_gravity"].mean(),
    )
