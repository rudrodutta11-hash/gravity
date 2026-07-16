"""Streaming data-quality comparison across SkillCorner match files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def scan_match(data_root: str | Path, match_id: str) -> dict[str, Any]:
    root = Path(data_root) / "matches" / str(match_id)
    metadata = json.loads((root / f"{match_id}_match.json").read_text(encoding="utf-8"))
    pitch_length = float(metadata["pitch_length"])
    pitch_width = float(metadata["pitch_width"])
    frame_count = 0
    periods: set[int] = set()
    ball_available = 0
    possession_labelled = 0
    position_counts: list[int] = []
    detected_positions = 0
    all_positions = 0
    implausible_coordinates = 0
    with (root / f"{match_id}_tracking_extrapolated.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("period") not in (1, 2) or row.get("timestamp") is None:
                continue
            frame_count += 1
            periods.add(int(row["period"]))
            ball = row.get("ball_data") or {}
            if ball.get("x") is not None and ball.get("y") is not None:
                ball_available += 1
            if (row.get("possession") or {}).get("group") in ("home team", "away team"):
                possession_labelled += 1
            players = row.get("player_data") or []
            position_counts.append(len(players))
            all_positions += len(players)
            detected_positions += sum(position.get("is_detected") is True for position in players)
            implausible_coordinates += sum(
                position.get("x") is not None
                and position.get("y") is not None
                and (
                    abs(float(position["x"])) > pitch_length / 2.0 + 10.0
                    or abs(float(position["y"])) > pitch_width / 2.0 + 10.0
                )
                for position in players
            )
    phases = pd.read_csv(root / f"{match_id}_phases_of_play.csv")
    names = [
        " ".join(
            part.strip()
            for part in (player.get("first_name"), player.get("last_name"))
            if part and part.strip()
        )
        for player in metadata["players"]
    ]
    positions = np.asarray(position_counts, dtype=float)
    both_periods = periods == {1, 2}
    ball_pct = 100.0 * ball_available / max(1, frame_count)
    possession_pct = 100.0 * possession_labelled / max(1, frame_count)
    detected_pct = 100.0 * detected_positions / max(1, all_positions)
    severe_missing_pct = 100.0 * float((positions < 20).mean()) if len(positions) else 100.0
    coordinate_error_pct = 100.0 * implausible_coordinates / max(1, all_positions)
    identity_pct = 100.0 * sum(bool(name) for name in names) / max(1, len(names))
    score = (
        15.0 * float(both_periods)
        + 20.0 * min(float(positions.mean()) / 22.0, 1.0)
        + 10.0 * min(float(np.quantile(positions, 0.10)) / 22.0, 1.0)
        + 15.0 * ball_pct / 100.0
        + 10.0 * possession_pct / 100.0
        + 10.0 * detected_pct / 100.0
        + 10.0 * identity_pct / 100.0
        + 10.0 * max(0.0, 1.0 - severe_missing_pct / 100.0)
    )
    return {
        "match_id": str(match_id),
        "date_time": metadata.get("date_time"),
        "home_team": metadata["home_team"]["name"],
        "away_team": metadata["away_team"]["name"],
        "tracking_frames": frame_count,
        "both_periods": both_periods,
        "mean_players_per_frame": float(positions.mean()),
        "p10_players_per_frame": float(np.quantile(positions, 0.10)),
        "severe_missing_frame_percentage": severe_missing_pct,
        "ball_available_percentage": ball_pct,
        "possession_label_percentage": possession_pct,
        "direct_detection_percentage": detected_pct,
        "implausible_coordinate_percentage": coordinate_error_pct,
        "named_identity_percentage": identity_pct,
        "phase_count": int(len(phases)),
        "attacking_phase_count_home": int((phases["attacking_side_id"] == 1).sum()),
        "attacking_phase_count_away": int((phases["attacking_side_id"] == 2).sum()),
        "quality_score": score,
    }


def scan_all_matches(
    data_root: str | Path,
    match_ids: list[str],
    output_path: str | Path,
) -> pd.DataFrame:
    rows = []
    for index, match_id in enumerate(match_ids, start=1):
        print(f"quality scan {index}/{len(match_ids)}: {match_id}", flush=True)
        rows.append(scan_match(data_root, match_id))
    table = pd.DataFrame(rows).sort_values("quality_score", ascending=False).reset_index(drop=True)
    table.insert(0, "quality_rank", np.arange(1, len(table) + 1))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    return table
