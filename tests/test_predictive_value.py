from __future__ import annotations

import pandas as pd

from src.predictive_value import assign_gravity_groups, resolve_possession


def test_gravity_groups_are_local_to_match_team_and_state() -> None:
    rows = []
    for state in ("on_ball", "off_ball"):
        for index in range(20):
            rows.append(
                {
                    "match_id": "1",
                    "team": "home",
                    "involvement_state": state,
                    "mean_raw_gravity": float(index),
                }
            )
    grouped = assign_gravity_groups(pd.DataFrame(rows))
    counts = grouped.groupby("involvement_state")["gravity_group"].value_counts()
    for state in ("on_ball", "off_ball"):
        assert counts[state, "bottom"] == 5
        assert counts[state, "middle"] == 10
        assert counts[state, "top"] == 5


def test_possession_chains_adjacent_same_team_phases() -> None:
    phases = pd.DataFrame(
        {
            "period": [1, 1, 1],
            "frame_start": [100, 120, 150],
            "frame_end": [120, 150, 170],
            "team_id_key": ["10", "10", "20"],
            "team_in_possession_phase_type": ["build_up", "create", "direct"],
            "team_possession_loss_in_phase": [False, True, True],
        }
    )
    possession = resolve_possession(phases, period=1, boundary_frame=110, team_id="10")
    assert possession is not None
    assert possession["possession_start_frame"] == 100
    assert possession["possession_end_frame"] == 150
    assert possession["phase_type"] == "build_up"


def test_possession_resolution_rejects_wrong_team_at_boundary() -> None:
    phases = pd.DataFrame(
        {
            "period": [1],
            "frame_start": [100],
            "frame_end": [120],
            "team_id_key": ["20"],
            "team_in_possession_phase_type": ["direct"],
            "team_possession_loss_in_phase": [True],
        }
    )
    assert resolve_possession(phases, 1, 110, "10") is None
