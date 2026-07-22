from __future__ import annotations

import numpy as np
import pandas as pd

from src.coordinate_utils import flip_pitch_coordinates
from src.predictive_value import (
    _fit_effect,
    _future_event_outcomes,
    benjamini_hochberg,
    classify_primary_results,
    fixed_window_end_location,
    make_possession_cluster_id,
    oriented_ball_progression,
    possession_retention_for_window,
    standardize_gravity_predictor,
    zone_entry_from_outside,
)


def _events(rows: list[dict[str, object]]) -> pd.DataFrame:
    defaults: dict[str, object] = {
        "occurrence_frame": 0,
        "team_id_key": "10",
        "end_type": "",
        "event_type": "",
        "pass_outcome": "",
        "first_line_break": False,
        "second_last_line_break": False,
        "last_line_break": False,
        "attacking_side": "left_to_right",
        "x_start": 0.0,
        "x_end": 0.0,
        "n_opponents_bypassed": 0.0,
        "player_id_key": "8",
        "received": False,
        "received_in_space": False,
        "separation_gain": 0.0,
        "player_targeted_xthreat": 0.0,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def _future_events(events: pd.DataFrame) -> dict[str, float | bool]:
    return _future_event_outcomes(
        events,
        boundary_frame=100,
        window_end_frame=110,
        selected_player_id="9",
        team_id="10",
    )


def test_event_exactly_at_end_frame_is_excluded() -> None:
    result = _future_events(_events([{"occurrence_frame": 100, "end_type": "shot"}]))
    assert result["shot"] is False


def test_event_on_next_frame_is_included() -> None:
    result = _future_events(_events([{"occurrence_frame": 101, "end_type": "shot"}]))
    assert result["shot"] is True


def test_fixed_outcome_window_stops_at_possession_loss() -> None:
    times = np.arange(0.0, 2.1, 0.1)
    assert fixed_window_end_location(times, 5, 12, 5.0) == 12


def test_post_boundary_coordinates_do_not_enter_gravity_predictor() -> None:
    base = pd.DataFrame(
        {
            "mean_raw_gravity": [1.0, 2.0, 3.0],
            "future_ball_x": [10.0, 20.0, 30.0],
            "ball_progression_m": [1.0, 2.0, 3.0],
        }
    )
    changed = base.copy()
    changed[["future_ball_x", "ball_progression_m"]] = [[999.0, -400.0]] * 3
    np.testing.assert_allclose(
        standardize_gravity_predictor(base)["gravity_z"],
        standardize_gravity_predictor(changed)["gravity_z"],
    )


def test_attacking_third_entry_requires_start_outside() -> None:
    assert np.isnan(zone_entry_from_outside(True, [True, True]))
    assert zone_entry_from_outside(False, [False, True]) is True


def test_penalty_area_entry_requires_start_outside() -> None:
    assert np.isnan(zone_entry_from_outside(True, [False, True]))
    assert zone_entry_from_outside(False, [False, False]) is False


def test_ball_progression_is_toward_goal_after_orientation() -> None:
    assert oriented_ball_progression(40.0, 50.0) == 10.0
    raw_start_x, _ = flip_pitch_coordinates(40.0, 34.0)
    raw_end_x, _ = flip_pitch_coordinates(50.0, 34.0)
    oriented_start_x, _ = flip_pitch_coordinates(raw_start_x, 34.0)
    oriented_end_x, _ = flip_pitch_coordinates(raw_end_x, 34.0)
    assert oriented_ball_progression(oriented_start_x, oriented_end_x) == 10.0


def test_opposing_team_events_are_excluded() -> None:
    result = _future_events(
        _events([{"occurrence_frame": 101, "team_id_key": "20", "end_type": "shot"}])
    )
    assert result["shot"] is False


def test_possession_end_window_has_no_retention_outcome() -> None:
    assert np.isnan(possession_retention_for_window(None, 10.0, 20.0))
    assert possession_retention_for_window(5.0, 10.0, 15.0) is True


def _model_data(n: int = 120) -> pd.DataFrame:
    gravity = np.linspace(-2.0, 2.0, n)
    return pd.DataFrame(
        {
            "gravity_z": gravity,
            "outcome": gravity + 0.1 * np.sin(np.arange(n)),
            "possession_key": [f"p{i}" for i in range(n)],
            "set_piece": np.arange(n) < 20,
            "start_ball_x_m": np.linspace(20.0, 80.0, n),
            "start_ball_centrality": 0.5,
            "mean_data_confidence": 0.9,
            "duration_s": 1.0,
            "involvement_state": "off_ball",
            "transition_phase": False,
            "match_id": "1",
            "team": "home",
            "position_group": "Midfielder",
        }
    )


def test_set_piece_removal_changes_only_open_play_sample() -> None:
    data = _model_data()
    full = _fit_effect(data, "outcome", "fully_controlled")
    open_play = _fit_effect(data, "outcome", "fully_controlled_open_play")
    assert full is not None and open_play is not None
    assert full["n"] == 120
    assert open_play["n"] == 100


def test_known_positive_gravity_effect_recovers_positive_coefficient() -> None:
    data = _model_data(300)
    fitted = _fit_effect(data, "outcome", "unadjusted")
    assert fitted is not None
    assert fitted["coefficient"] > 0.9
    assert fitted["ci_low"] > 0.0


def test_no_gravity_effect_has_no_systematic_relationship() -> None:
    n = 400
    data = pd.DataFrame(
        {
            "gravity_z": np.tile([-1.0, 1.0], n // 2),
            "outcome": np.repeat([-1.0, 1.0], n // 2),
            "possession_key": [f"p{i}" for i in range(n)],
        }
    )
    fitted = _fit_effect(data, "outcome", "unadjusted")
    assert fitted is not None
    assert abs(fitted["coefficient"]) < 1e-10
    assert fitted["p_value"] > 0.9


def test_involvements_in_same_possession_share_cluster_identifier() -> None:
    first = make_possession_cluster_id("1", "home", 1, 100, 180)
    second = make_possession_cluster_id("1", "home", 1, 100, 180)
    other = make_possession_cluster_id("1", "home", 1, 181, 220)
    assert first == second
    assert first != other


def _classification_table(coefficients: list[float], p_values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "coefficient": coefficients,
            "p_value_adjusted_bh": p_values,
            "open_play_coefficient": coefficients,
            "sign_stability": 1.0,
            "single_match_sign_driver": False,
            "n": 1000,
        }
    )


def test_report_classification_positive_inconsistent_negative_and_null() -> None:
    assert classify_primary_results(
        _classification_table([0.3, 0.2, 0.1], [0.01, 0.02, 0.03])
    ) == "provisional_positive"
    assert classify_primary_results(
        _classification_table([0.3, -0.2, 0.1], [0.01, 0.02, 0.5])
    ) == "directionally_inconsistent"
    assert classify_primary_results(
        _classification_table([-0.3, -0.2, -0.1], [0.01, 0.02, 0.03])
    ) == "evidence_against_positive_outcome_hypothesis"
    assert classify_primary_results(
        _classification_table([0.1, -0.1, 0.0], [0.4, 0.6, 1.0])
    ) == "null"


def test_benjamini_hochberg_adjustment_is_monotone_by_rank() -> None:
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.04, 0.04])
