"""Tests for smoothed central-difference velocity estimation."""

import numpy as np

from src.config import VelocityConfig
from src.velocity import calculate_velocity


def test_constant_velocity_with_central_differences() -> None:
    time = np.arange(0.0, 1.0, 0.1)
    velocity = calculate_velocity(
        2.0 * time,
        -1.0 * time,
        time,
        config=VelocityConfig(smoothing_window=1, max_time_gap_s=0.11),
    )
    np.testing.assert_allclose(velocity["vx"], 2.0, atol=1e-12)
    np.testing.assert_allclose(velocity["vy"], -1.0, atol=1e-12)
    np.testing.assert_allclose(velocity["speed"], np.sqrt(5.0), atol=1e-12)
    np.testing.assert_allclose(velocity["ax"], 0.0, atol=1e-12)
    np.testing.assert_allclose(velocity["ay"], 0.0, atol=1e-12)
    np.testing.assert_allclose(velocity["acceleration"], 0.0, atol=1e-12)


def test_missing_positions_split_velocity_segments() -> None:
    velocity = calculate_velocity(
        [0.0, 0.1, np.nan, 0.3, 0.4],
        [0.0, 0.0, np.nan, 0.0, 0.0],
        [0.0, 0.1, 0.2, 0.3, 0.4],
        config=VelocityConfig(smoothing_window=1, max_time_gap_s=0.11),
    )
    assert np.isnan(velocity.loc[2, "speed"])
    np.testing.assert_allclose(velocity.loc[[0, 1, 3, 4], "vx"], 1.0)


def test_impossible_speed_is_filtered() -> None:
    velocity = calculate_velocity(
        [0.0, 10.0, 20.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.1, 0.2],
        config=VelocityConfig(smoothing_window=1, max_speed_mps=12.0, max_time_gap_s=0.11),
    )
    assert velocity["speed"].isna().all()
