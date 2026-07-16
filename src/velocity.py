"""Robust, smoothed player-velocity estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import VelocityConfig


def _contiguous_segments(
    time: np.ndarray,
    valid: np.ndarray,
    period: np.ndarray,
    max_time_gap_s: float,
) -> list[np.ndarray]:
    """Return valid index runs without substitutions, period breaks, or gaps."""

    segments: list[np.ndarray] = []
    current: list[int] = []
    for index in range(len(time)):
        continues = (
            bool(valid[index])
            and bool(current)
            and period[index] == period[current[-1]]
            and 0 < time[index] - time[current[-1]] <= max_time_gap_s
        )
        if not valid[index]:
            if current:
                segments.append(np.asarray(current, dtype=int))
                current = []
        elif continues:
            current.append(index)
        else:
            if current:
                segments.append(np.asarray(current, dtype=int))
            current = [index]
    if current:
        segments.append(np.asarray(current, dtype=int))
    return segments


def _central_difference(values: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Differentiate one contiguous finite segment using central differences."""

    derivative = np.full(values.shape, np.nan, dtype=float)
    if len(values) < 2:
        return derivative
    derivative[0] = (values[1] - values[0]) / (time[1] - time[0])
    derivative[-1] = (values[-1] - values[-2]) / (time[-1] - time[-2])
    if len(values) > 2:
        derivative[1:-1] = (values[2:] - values[:-2]) / (
            time[2:] - time[:-2]
        )
    return derivative


def calculate_velocity(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    time: pd.Series | np.ndarray,
    period: pd.Series | np.ndarray | None = None,
    config: VelocityConfig | None = None,
) -> pd.DataFrame:
    """Calculate vx, vy, and speed for one player.

    Missing runs split the calculation, so substitutions are not bridged. Raw
    velocities use central differences and are then smoothed within each valid
    run. Samples above the configured physical speed limit are discarded.
    """

    config = config or VelocityConfig()
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    time_values = np.asarray(time, dtype=float)
    period_values = (
        np.ones(len(time_values), dtype=int)
        if period is None
        else np.asarray(period)
    )
    if not (len(x_values) == len(y_values) == len(time_values) == len(period_values)):
        raise ValueError("x, y, time, and period must have equal lengths")

    valid = np.isfinite(x_values) & np.isfinite(y_values) & np.isfinite(time_values)
    segments = _contiguous_segments(
        time_values, valid, period_values, config.max_time_gap_s
    )
    vx = np.full(len(time_values), np.nan, dtype=float)
    vy = np.full(len(time_values), np.nan, dtype=float)

    for indices in segments:
        raw_vx = _central_difference(x_values[indices], time_values[indices])
        raw_vy = _central_difference(y_values[indices], time_values[indices])
        raw_impossible = np.hypot(raw_vx, raw_vy) > config.max_speed_mps
        raw_vx[raw_impossible] = np.nan
        raw_vy[raw_impossible] = np.nan
        window = max(1, int(config.smoothing_window))
        vx[indices] = (
            pd.Series(raw_vx)
            .rolling(window, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )
        vy[indices] = (
            pd.Series(raw_vy)
            .rolling(window, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )
        # Do not allow rolling averages to fill a sample whose raw derivative
        # was itself physically impossible.
        vx[indices[raw_impossible]] = np.nan
        vy[indices[raw_impossible]] = np.nan

    speed = np.hypot(vx, vy)
    impossible = speed > config.max_speed_mps
    vx[impossible] = np.nan
    vy[impossible] = np.nan
    speed[impossible] = np.nan
    acceleration_x = np.full(len(time_values), np.nan, dtype=float)
    acceleration_y = np.full(len(time_values), np.nan, dtype=float)
    velocity_valid = np.isfinite(vx) & np.isfinite(vy) & np.isfinite(time_values)
    acceleration_segments = _contiguous_segments(
        time_values, velocity_valid, period_values, config.max_time_gap_s
    )
    for indices in acceleration_segments:
        raw_ax = _central_difference(vx[indices], time_values[indices])
        raw_ay = _central_difference(vy[indices], time_values[indices])
        raw_impossible = (
            np.hypot(raw_ax, raw_ay) > config.max_acceleration_mps2
        )
        raw_ax[raw_impossible] = np.nan
        raw_ay[raw_impossible] = np.nan
        window = max(1, int(config.acceleration_smoothing_window))
        acceleration_x[indices] = (
            pd.Series(raw_ax)
            .rolling(window, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )
        acceleration_y[indices] = (
            pd.Series(raw_ay)
            .rolling(window, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )
        acceleration_x[indices[raw_impossible]] = np.nan
        acceleration_y[indices[raw_impossible]] = np.nan
    acceleration = np.hypot(acceleration_x, acceleration_y)
    return pd.DataFrame(
        {
            "vx": vx,
            "vy": vy,
            "speed": speed,
            "ax": acceleration_x,
            "ay": acceleration_y,
            "acceleration": acceleration,
        }
    )


def add_player_velocities(
    tracking: pd.DataFrame,
    players: tuple[str, ...] | list[str],
    config: VelocityConfig | None = None,
) -> pd.DataFrame:
    """Add smoothed velocity and acceleration columns for each player."""

    result = tracking.copy()
    for player in players:
        velocity = calculate_velocity(
            result[f"{player}_x"],
            result[f"{player}_y"],
            result["time_s"],
            result.get("period"),
            config,
        )
        for component in ("vx", "vy", "speed", "ax", "ay", "acceleration"):
            result[f"{player}_{component}"] = velocity[component].to_numpy()
    return result
