"""Tests for defensive displacement relative to block motion."""

import numpy as np
import pandas as pd

from src.config import DisplacementConfig
from src.displacement import calculate_defensive_displacement


def _tracking(one_breaks_shape: bool) -> pd.DataFrame:
    time = np.arange(80) * 0.04
    shift = np.linspace(0.0, -8.0, len(time))
    extra = np.linspace(0.0, -6.0, len(time)) if one_breaks_shape else 0.0
    return pd.DataFrame(
        {
            "period": 1,
            "frame": np.arange(len(time)),
            "time_s": time,
            "D1_x": 75.0 + shift + extra,
            "D1_y": 34.0,
            "D2_x": 82.0 + shift,
            "D2_y": 44.0,
            "D3_x": 90.0 + shift,
            "D3_y": 20.0,
        }
    )


def test_whole_block_shift_has_near_zero_relative_displacement() -> None:
    result = calculate_defensive_displacement(
        _tracking(False),
        ("D1", "D2", "D3"),
        DisplacementConfig(structural_baseline_seconds=0.5),
    )
    late = result.loc[result["frame"] > 40, "normalized_displacement"]
    assert late.max() < 1e-10


def test_defender_abandoning_relative_zone_has_displacement() -> None:
    result = calculate_defensive_displacement(
        _tracking(True),
        ("D1", "D2", "D3"),
        DisplacementConfig(structural_baseline_seconds=0.5),
    )
    d1_late = result.loc[
        (result["defender"] == "D1") & (result["frame"] > 40),
        "normalized_displacement",
    ]
    d2_late = result.loc[
        (result["defender"] == "D2") & (result["frame"] > 40),
        "normalized_displacement",
    ]
    assert d1_late.mean() > d2_late.mean()

