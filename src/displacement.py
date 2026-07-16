"""Defender displacement relative to the moving defensive block."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DisplacementConfig


def _time_lookback_indices(
    time_s: np.ndarray,
    period: np.ndarray,
    seconds: float,
) -> np.ndarray:
    """Return the closest earlier sample at least ``seconds`` behind."""

    result = np.full(len(time_s), -1, dtype=int)
    for period_value in pd.unique(period):
        indices = np.flatnonzero(period == period_value)
        times = time_s[indices]
        for local_index, global_index in enumerate(indices):
            prior = int(np.searchsorted(times, times[local_index] - seconds, side="right") - 1)
            if 0 <= prior < local_index:
                result[global_index] = indices[prior]
    return result


def calculate_defensive_displacement(
    tracking: pd.DataFrame,
    defenders: tuple[str, ...] | list[str],
    config: DisplacementConfig | None = None,
) -> pd.DataFrame:
    """Calculate local and structural block-relative displacement.

    Local temporal displacement is the change in a defender's position after
    subtracting the contemporaneous movement of the team centroid. Structural
    displacement compares the current relative position with a trailing rolling
    median, so no permanent formation position is assumed.
    """

    config = config or DisplacementConfig()
    if not defenders:
        raise ValueError("at least one defender is required")
    x_columns = [f"{defender}_x" for defender in defenders]
    y_columns = [f"{defender}_y" for defender in defenders]
    centroid_x = tracking[x_columns].mean(axis=1, skipna=True)
    centroid_y = tracking[y_columns].mean(axis=1, skipna=True)
    relative_distances = []
    for defender in defenders:
        relative_distances.append(
            np.hypot(
                tracking[f"{defender}_x"] - centroid_x,
                tracking[f"{defender}_y"] - centroid_y,
            )
        )
    compactness = pd.concat(relative_distances, axis=1).mean(axis=1, skipna=True)
    time = tracking["time_s"].to_numpy(dtype=float)
    period = tracking["period"].to_numpy()
    lookback = _time_lookback_indices(
        time, period, config.local_lookback_seconds
    )

    rows: list[pd.DataFrame] = []
    for defender in defenders:
        relative_x = tracking[f"{defender}_x"] - centroid_x
        relative_y = tracking[f"{defender}_y"] - centroid_y
        prior_x = np.full(len(tracking), np.nan, dtype=float)
        prior_y = np.full(len(tracking), np.nan, dtype=float)
        valid_prior = lookback >= 0
        prior_x[valid_prior] = relative_x.to_numpy()[lookback[valid_prior]]
        prior_y[valid_prior] = relative_y.to_numpy()[lookback[valid_prior]]
        local_raw = np.hypot(relative_x - prior_x, relative_y - prior_y)

        structural_raw = np.full(len(tracking), np.nan, dtype=float)
        for period_value in pd.unique(period):
            mask = period == period_value
            indices = np.flatnonzero(mask)
            if len(indices) < 2:
                continue
            period_time = time[indices]
            positive_deltas = np.diff(period_time)
            positive_deltas = positive_deltas[positive_deltas > 0]
            median_dt = float(np.median(positive_deltas)) if positive_deltas.size else 0.04
            window = max(2, int(round(config.structural_baseline_seconds / median_dt)))
            baseline_x = (
                pd.Series(relative_x.iloc[indices].to_numpy())
                .shift(1)
                .rolling(window, min_periods=2)
                .median()
                .to_numpy()
            )
            baseline_y = (
                pd.Series(relative_y.iloc[indices].to_numpy())
                .shift(1)
                .rolling(window, min_periods=2)
                .median()
                .to_numpy()
            )
            structural_raw[indices] = np.hypot(
                relative_x.iloc[indices].to_numpy() - baseline_x,
                relative_y.iloc[indices].to_numpy() - baseline_y,
            )

        local_normalized = np.clip(
            local_raw / config.local_normalization_scale_m, 0.0, 1.0
        )
        structural_normalized = np.clip(
            structural_raw / config.structural_normalization_scale_m, 0.0, 1.0
        )
        normalized_stack = np.column_stack(
            [local_normalized, structural_normalized]
        )
        normalized_counts = np.sum(np.isfinite(normalized_stack), axis=1)
        combined = np.divide(
            np.nansum(normalized_stack, axis=1),
            normalized_counts,
            out=np.zeros(len(tracking), dtype=float),
            where=normalized_counts > 0,
        )
        rows.append(
            pd.DataFrame(
                {
                    "period": tracking["period"].to_numpy(),
                    "frame": tracking["frame"].to_numpy(),
                    "defender": defender,
                    "defensive_centroid_x": centroid_x.to_numpy(),
                    "defensive_centroid_y": centroid_y.to_numpy(),
                    "defensive_compactness_m": compactness.to_numpy(),
                    "relative_position_x": relative_x.to_numpy(),
                    "relative_position_y": relative_y.to_numpy(),
                    "local_displacement_m": local_raw,
                    "local_displacement_normalized": local_normalized,
                    "structural_displacement_m": structural_raw,
                    "structural_displacement_normalized": structural_normalized,
                    "normalized_displacement": combined,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)
