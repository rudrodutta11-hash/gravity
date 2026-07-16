"""Synthetic behavioural validation for the Phase 2 model."""

import numpy as np
import pandas as pd

from src.data_loader import TrackingMatch
from src.gravity import AnalysisResult, analyse_player
from src.reporting import summarize_analysis


def _scenario(kind: str) -> AnalysisResult:
    frame_count = 80
    time = np.arange(frame_count) * 0.04
    progress = np.linspace(0.0, 1.0, frame_count)
    attacker_x = np.full(frame_count, 60.0)
    attacker_y = np.full(frame_count, 34.0)
    ball_x = attacker_x.copy()
    ball_y = attacker_y.copy()
    if kind == "no_reaction":
        d1x, d1y = np.full(frame_count, 100.0), np.full(frame_count, 0.0)
        d2x, d2y = np.full(frame_count, 100.0), np.full(frame_count, 68.0)
        d3x, d3y = np.full(frame_count, 5.0), np.full(frame_count, 0.0)
    elif kind == "normal":
        d1x, d1y = 72 - 7 * progress, np.full(frame_count, 34.0)
        d2x, d2y = np.full(frame_count, 80.0), np.full(frame_count, 45.0)
        d3x, d3y = np.full(frame_count, 90.0), np.full(frame_count, 20.0)
    elif kind == "collapse":
        d1x, d1y = 74 - 11 * progress, np.full(frame_count, 34.0)
        d2x, d2y = 72 - 9 * progress, 44 - 9 * progress
        d3x, d3y = np.full(frame_count, 90.0), np.full(frame_count, 20.0)
    elif kind == "block_shift":
        shift = -10 * progress
        d1x, d1y = 75 + shift, np.full(frame_count, 34.0)
        d2x, d2y = 82 + shift, np.full(frame_count, 45.0)
        d3x, d3y = 90 + shift, np.full(frame_count, 20.0)
    elif kind == "ball_follower":
        ball_x, ball_y = 80 - 8 * progress, np.full(frame_count, 50.0)
        d1x, d1y = 90 - 12 * progress, np.full(frame_count, 50.0)
        d2x, d2y = np.full(frame_count, 80.0), np.full(frame_count, 42.0)
        d3x, d3y = np.full(frame_count, 90.0), np.full(frame_count, 20.0)
    elif kind == "off_ball_run":
        attacker_x = 60 + 8 * progress
        ball_x, ball_y = np.full(frame_count, 55.0), np.full(frame_count, 18.0)
        d1x, d1y = 75 - 5 * progress, np.full(frame_count, 34.0)
        d2x, d2y = np.full(frame_count, 82.0), np.full(frame_count, 45.0)
        d3x, d3y = np.full(frame_count, 90.0), np.full(frame_count, 20.0)
    elif kind == "penalty_crowd":
        attacker_x = np.full(frame_count, 94.0)
        ball_x = attacker_x.copy()
        d1x, d1y = np.full(frame_count, 96.0), np.full(frame_count, 32.0)
        d2x, d2y = np.full(frame_count, 98.0), np.full(frame_count, 36.0)
        d3x, d3y = np.full(frame_count, 91.0), np.full(frame_count, 34.0)
    else:
        raise ValueError(kind)
    home = pd.DataFrame(
        {
            "period": 1,
            "frame": np.arange(frame_count),
            "time_s": time,
            "Player10_x": attacker_x,
            "Player10_y": attacker_y,
            "Player8_x": 50.0,
            "Player8_y": 18.0,
            "Player1_x": 15.0,
            "Player1_y": 34.0,
            "ball_x": ball_x,
            "ball_y": ball_y,
        }
    )
    away = pd.DataFrame(
        {
            "period": 1,
            "frame": np.arange(frame_count),
            "time_s": time,
            "Player4_x": d1x,
            "Player4_y": d1y,
            "Player5_x": d2x,
            "Player5_y": d2y,
            "Player2_x": d3x,
            "Player2_y": d3y,
            "ball_x": ball_x,
            "ball_y": ball_y,
        }
    )
    match = TrackingMatch(
        home,
        away,
        ("Player10", "Player8", "Player1"),
        ("Player4", "Player5", "Player2"),
        105.0,
        68.0,
        "home",
        (),
    )
    return analyse_player(match, "home", "Player10")


def test_no_reaction_is_near_zero_and_collapsing_defenders_raise_raw_gravity() -> None:
    no_reaction = _scenario("no_reaction")
    collapse = _scenario("collapse")
    normal = _scenario("normal")
    assert no_reaction.frames["raw_gravity"].max() < 0.01
    assert normal.frames["raw_gravity"].max() > 0
    collapse_peak = collapse.frames["raw_gravity"].max()
    assert collapse_peak > 0
    assert collapse_peak > normal.frames["raw_gravity"].max()


def test_penalty_crowd_can_have_high_raw_but_ordinary_above_expectation() -> None:
    penalty = _scenario("penalty_crowd")
    collapse = _scenario("collapse")
    assert penalty.frames["raw_gravity"].max() > 0.4
    assert penalty.frames["gravity_above_expectation"].max() < collapse.frames[
        "gravity_above_expectation"
    ].max()


def test_block_shift_is_not_mistaken_for_individual_displacement() -> None:
    block = _scenario("block_shift")
    assert block.frames.loc[40:, "mean_normalized_displacement"].max() < 1e-10


def test_ball_following_is_discounted_against_off_ball_tracking() -> None:
    ball_follower = _scenario("ball_follower")
    off_ball = _scenario("off_ball_run")
    assert ball_follower.frames["raw_gravity"].isna().all()
    assert off_ball.frames["raw_gravity"].max() > 0


def test_primary_user_facing_gravity_score_is_never_negative() -> None:
    for kind in ("no_reaction", "normal", "collapse", "penalty_crowd"):
        result = _scenario(kind)
        summary = summarize_analysis(result)
        assert (result.frames["raw_gravity"].dropna() >= 0).all()
        assert summary["gravity_score"] is None or summary["gravity_score"] >= 0


def test_radius_and_movement_audit_columns_are_preserved() -> None:
    collapse = _scenario("collapse")
    for radius in (3, 5, 8, 12):
        assert f"within_{radius}m" in collapse.defenders
        assert f"entered_{radius}m" in collapse.defenders
        assert f"exited_{radius}m" in collapse.defenders
    for column in (
        "distance_m",
        "closing_to_player_mps",
        "closing_to_ball_mps",
        "reaction_coefficient",
        "local_displacement_m",
        "structural_displacement_m",
    ):
        assert column in collapse.defenders
