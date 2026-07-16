"""A separate, explicitly approximate teammate-space measure."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SpaceCreatedConfig


def _lookback_indices(
    time_s: np.ndarray, period: np.ndarray, seconds: float
) -> np.ndarray:
    result = np.full(len(time_s), -1, dtype=int)
    for period_value in pd.unique(period):
        indices = np.flatnonzero(period == period_value)
        times = time_s[indices]
        for local_index, global_index in enumerate(indices):
            prior = int(np.searchsorted(times, times[local_index] - seconds, side="right") - 1)
            if 0 <= prior < local_index:
                result[global_index] = indices[prior]
    return result


def calculate_space_created_proxy(
    attack: pd.DataFrame,
    defense: pd.DataFrame,
    teammates: tuple[str, ...] | list[str],
    defenders: tuple[str, ...] | list[str],
    config: SpaceCreatedConfig | None = None,
) -> pd.DataFrame:
    """Estimate teammate space gains without folding them into Gravity."""

    config = config or SpaceCreatedConfig()
    keys = ["period", "frame"]
    defense_columns = [
        *keys,
        *[column for defender in defenders for column in (f"{defender}_x", f"{defender}_y")],
    ]
    aligned = attack[[*keys, "time_s"]].merge(
        defense[defense_columns], on=keys, how="left", validate="one_to_one"
    )
    nearest_columns: list[np.ndarray] = []
    for teammate in teammates:
        distances = []
        for defender in defenders:
            distances.append(
                np.hypot(
                    attack[f"{teammate}_x"].to_numpy()
                    - aligned[f"{defender}_x"].to_numpy(),
                    attack[f"{teammate}_y"].to_numpy()
                    - aligned[f"{defender}_y"].to_numpy(),
                )
            )
        if distances:
            stack = np.column_stack(distances)
            finite = np.isfinite(stack)
            nearest = np.full(len(stack), np.nan, dtype=float)
            valid_rows = finite.any(axis=1)
            nearest[valid_rows] = np.nanmin(stack[valid_rows], axis=1)
            nearest_columns.append(nearest)

    time = aligned["time_s"].to_numpy(dtype=float)
    period = aligned["period"].to_numpy()
    prior = _lookback_indices(time, period, config.lookback_seconds)
    meaningful_count = np.zeros(len(aligned), dtype=float)
    mean_gain = np.zeros(len(aligned), dtype=float)
    if nearest_columns:
        nearest = np.column_stack(nearest_columns)
        gains = np.full_like(nearest, np.nan, dtype=float)
        valid_prior = prior >= 0
        gains[valid_prior] = nearest[valid_prior] - nearest[prior[valid_prior]]
        meaningful_count = np.nansum(gains >= config.meaningful_gain_m, axis=1)
        positive = np.where(gains > 0, gains, np.nan)
        counts = np.sum(np.isfinite(positive), axis=1)
        mean_gain = np.divide(
            np.nansum(positive, axis=1),
            counts,
            out=np.zeros(len(aligned), dtype=float),
            where=counts > 0,
        )

    defender_x = aligned[[f"{defender}_x" for defender in defenders]]
    defender_y = aligned[[f"{defender}_y" for defender in defenders]]
    centroid_x = defender_x.mean(axis=1, skipna=True)
    centroid_y = defender_y.mean(axis=1, skipna=True)
    compactness_parts = [
        np.hypot(
            aligned[f"{defender}_x"] - centroid_x,
            aligned[f"{defender}_y"] - centroid_y,
        )
        for defender in defenders
    ]
    compactness = pd.concat(compactness_parts, axis=1).mean(axis=1, skipna=True).to_numpy()
    compactness_change = np.full(len(aligned), np.nan, dtype=float)
    valid_prior = prior >= 0
    compactness_change[valid_prior] = (
        compactness[valid_prior] - compactness[prior[valid_prior]]
    )
    teammate_denominator = max(1, len(teammates))
    proxy = np.clip(
        0.50 * meaningful_count / teammate_denominator
        + 0.35 * np.clip(mean_gain / config.gain_normalization_m, 0.0, 1.0)
        + 0.15
        * np.clip(
            np.nan_to_num(compactness_change, nan=0.0)
            / config.compactness_normalization_m,
            0.0,
            1.0,
        ),
        0.0,
        1.0,
    )
    return pd.DataFrame(
        {
            "period": aligned["period"],
            "frame": aligned["frame"],
            "teammates_gaining_space": meaningful_count,
            "mean_teammate_space_gain_m": mean_gain,
            "defensive_compactness_change_m": compactness_change,
            "space_created_proxy": proxy,
        }
    )
