"""Group dense frame samples into interpretable involvement windows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import InvolvementWindowConfig


def group_involvements(
    frames: pd.DataFrame,
    config: InvolvementWindowConfig | None = None,
) -> pd.DataFrame:
    """Return one row per continuous near-ball/high-attention involvement."""

    config = config or InvolvementWindowConfig()
    eligible = frames.get("included", frames["valid_frame"])
    trigger = eligible & (
        frames["near_ball"]
        | frames["on_ball"]
        | (frames["raw_gravity"] >= config.attention_threshold)
    )
    candidates = frames.loc[trigger].sort_values(["period", "time_s"]).copy()
    output_columns = [
        "involvement_id",
        "period",
        "start_frame",
        "end_frame",
        "start_time_s",
        "end_time_s",
        "duration_s",
        "peak_frame",
        "peak_time_s",
        "involvement_state",
        "on_ball_frame_percentage",
        "mean_raw_gravity",
        "peak_raw_gravity",
        "raw_gravity_auc",
        "mean_expected_gravity",
        "mean_gravity_above_expectation",
        "peak_gravity_above_expectation",
        "gravity_above_expectation_auc",
        "defenders_attracted",
        "maximum_reacting_defenders",
        "average_committed_defenders",
        "second_defender_attracted",
        "average_player_directed_reaction",
        "average_closing_defenders",
        "average_defensive_displacement",
        "mean_space_created_proxy",
        "mean_data_confidence",
        "directly_detected_player_percentage",
        "low_confidence_frame_percentage",
        "confidence_flag",
        "confidence_reasons",
        "possession_retained",
        "ball_progressed_afterward",
    ]
    if candidates.empty:
        return pd.DataFrame(columns=output_columns)
    new_group = (
        candidates["period"].ne(candidates["period"].shift())
        | candidates["time_s"].diff().gt(config.max_gap_seconds)
    )
    candidates["involvement_id"] = new_group.cumsum().astype(int)
    rows: list[dict[str, object]] = []
    nearby_column = (
        "defenders_within_8m"
        if "defenders_within_8m" in frames
        else "valid_defenders"
    )
    for involvement_id, window in candidates.groupby("involvement_id"):
        start = window.iloc[0]
        end = window.iloc[-1]
        times = window["time_s"].to_numpy(dtype=float)
        raw_gravity = window["raw_gravity"].to_numpy(dtype=float)
        above_expectation = window["gravity_above_expectation"].to_numpy(dtype=float)
        raw_auc = (
            float(np.trapezoid(raw_gravity, times)) if len(window) > 1 else 0.0
        )
        above_auc = (
            float(np.trapezoid(above_expectation, times))
            if len(window) > 1
            else 0.0
        )
        peak_index = window["raw_gravity"].idxmax()
        peak = window.loc[peak_index]
        on_ball_share = float(window["on_ball"].mean())
        involvement_state = "on_ball" if bool(window["on_ball"].any()) else "off_ball"
        second_defender_sustained = bool(
            window["committed_defenders"]
            .ge(2)
            .rolling(5, min_periods=5)
            .sum()
            .ge(5)
            .any()
        )
        future = frames.loc[
            (frames["period"] == end["period"])
            & (frames["time_s"] > end["time_s"])
            & (
                frames["time_s"]
                <= end["time_s"] + config.ball_progress_lookahead_seconds
            )
        ]
        ball_progress = False
        if np.isfinite(end["ball_x"]) and not future["ball_x"].dropna().empty:
            ball_progress = bool(
                future["ball_x"].max() - end["ball_x"]
                >= config.ball_progress_threshold_m
            )
        rows.append(
            {
                "involvement_id": int(involvement_id),
                "period": int(start["period"]),
                "start_frame": int(start["frame"]),
                "end_frame": int(end["frame"]),
                "start_time_s": float(start["time_s"]),
                "end_time_s": float(end["time_s"]),
                "duration_s": float(end["time_s"] - start["time_s"]),
                "peak_frame": int(peak["frame"]),
                "peak_time_s": float(peak["time_s"]),
                "involvement_state": involvement_state,
                "on_ball_frame_percentage": 100.0 * on_ball_share,
                "mean_raw_gravity": float(window["raw_gravity"].mean()),
                "peak_raw_gravity": float(window["raw_gravity"].max()),
                "raw_gravity_auc": raw_auc,
                "mean_expected_gravity": float(window["expected_gravity"].mean()),
                "mean_gravity_above_expectation": float(
                    window["gravity_above_expectation"].mean()
                ),
                "peak_gravity_above_expectation": float(
                    window["gravity_above_expectation"].max()
                ),
                "gravity_above_expectation_auc": above_auc,
                "defenders_attracted": float(window[nearby_column].max()),
                "maximum_reacting_defenders": float(
                    window["committed_defenders"].max()
                ),
                "average_committed_defenders": float(
                    window["committed_defenders"].mean()
                ),
                "second_defender_attracted": second_defender_sustained,
                "average_player_directed_reaction": float(
                    window["mean_reaction_coefficient"].mean()
                ),
                "average_closing_defenders": float(
                    window["closing_defenders"].mean()
                ),
                "average_defensive_displacement": float(
                    window["mean_normalized_displacement"].mean()
                ),
                "mean_space_created_proxy": float(
                    window["space_created_proxy"].mean()
                ),
                "mean_data_confidence": float(
                    window["frame_data_confidence"].mean()
                ),
                "directly_detected_player_percentage": float(
                    window["directly_detected_player_percentage"].mean()
                ),
                "low_confidence_frame_percentage": float(
                    100.0 * window["low_confidence_frame"].mean()
                ),
                "confidence_flag": (
                    "low_confidence"
                    if window["low_confidence_frame"].mean() > 0.5
                    else "mixed_confidence"
                    if window["low_confidence_frame"].any()
                    else "high_confidence"
                ),
                "confidence_reasons": ",".join(
                    sorted(
                        set(window.loc[window["low_confidence_frame"], "confidence_flag"])
                        - {"high_confidence"}
                    )
                ),
                "possession_retained": bool(end["near_ball"]),
                "ball_progressed_afterward": ball_progress,
            }
        )
    return pd.DataFrame(rows, columns=output_columns)
