"""SkillCorner Open Data adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .base import MatchTrackingData, TrackingDataAdapter


def _timestamp_seconds(timestamp: str | None) -> float | None:
    if timestamp is None:
        return None
    parts = timestamp.split(":")
    if len(parts) != 3:
        raise ValueError(f"unexpected SkillCorner timestamp: {timestamp!r}")
    hours, minutes, seconds = parts
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


class SkillCornerAdapter(TrackingDataAdapter):
    """Stream one SkillCorner JSONL match into provider-independent tables."""

    def __init__(
        self,
        data_root: str | Path,
        *,
        outside_pitch_margin_m: float = 10.0,
    ) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.outside_pitch_margin_m = outside_pitch_margin_m

    def _match_directory(self, match_id: str) -> Path:
        flat = self.data_root / str(match_id)
        if flat.is_dir():
            return flat
        direct = self.data_root / "matches" / str(match_id)
        if direct.is_dir():
            return direct
        nested = self.data_root / "data" / "matches" / str(match_id)
        if nested.is_dir():
            return nested
        raise FileNotFoundError(
            f"SkillCorner match {match_id} not found under {self.data_root}; expected matches/{match_id}"
        )

    def load_match(self, match_id: str) -> MatchTrackingData:
        match_id = str(match_id)
        directory = self._match_directory(match_id)
        metadata_path = directory / f"{match_id}_match.json"
        tracking_path = directory / f"{match_id}_tracking_extrapolated.jsonl"
        if not metadata_path.exists() or not tracking_path.exists():
            raise FileNotFoundError(
                f"SkillCorner match {match_id} requires both match JSON and tracking JSONL"
            )
        metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
        pitch_length = float(metadata["pitch_length"])
        pitch_width = float(metadata["pitch_width"])
        home_team_id = str(metadata["home_team"]["id"])
        away_team_id = str(metadata["away_team"]["id"])
        player_rows: list[dict[str, Any]] = []
        player_team: dict[str, tuple[str, str]] = {}
        for player in metadata["players"]:
            player_id = str(player["id"])
            team_id = str(player["team_id"])
            team_group = "home" if team_id == home_team_id else "away"
            player_team[player_id] = (team_id, team_group)
            role = player.get("player_role") or {}
            player_rows.append(
                {
                    "player_id": player_id,
                    "team_id": team_id,
                    "team_group": team_group,
                    "player_name": " ".join(
                        part.strip()
                        for part in (player.get("first_name"), player.get("last_name"))
                        if part and part.strip()
                    ),
                    "short_name": player.get("short_name"),
                    "shirt_number": player.get("number"),
                    "position": role.get("name"),
                    "position_group": role.get("position_group"),
                    "is_goalkeeper": role.get("acronym") == "GK",
                    "start_time": player.get("start_time"),
                    "end_time": player.get("end_time"),
                }
            )

        frame_rows: list[tuple[Any, ...]] = []
        position_rows: list[tuple[Any, ...]] = []
        x_min = -pitch_length / 2.0 - self.outside_pitch_margin_m
        x_max = pitch_length / 2.0 + self.outside_pitch_margin_m
        y_min = -pitch_width / 2.0 - self.outside_pitch_margin_m
        y_max = pitch_width / 2.0 + self.outside_pitch_margin_m
        with tracking_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"invalid JSONL at {tracking_path}:{line_number}"
                    ) from exc
                period = record.get("period")
                timestamp = record.get("timestamp")
                if period not in (1, 2) or timestamp is None:
                    continue
                frame = int(record["frame"])
                time_s = _timestamp_seconds(timestamp)
                ball = record.get("ball_data") or {}
                ball_x_raw, ball_y_raw = ball.get("x"), ball.get("y")
                ball_valid = (
                    ball_x_raw is not None
                    and ball_y_raw is not None
                    and x_min <= float(ball_x_raw) <= x_max
                    and y_min <= float(ball_y_raw) <= y_max
                )
                ball_x = float(ball_x_raw) + pitch_length / 2.0 if ball_valid else np.nan
                ball_y = float(ball_y_raw) + pitch_width / 2.0 if ball_valid else np.nan
                ball_detected = ball.get("is_detected")
                ball_state = (
                    "missing"
                    if not ball_valid
                    else "detected"
                    if ball_detected is True
                    else "extrapolated"
                )
                possession = record.get("possession") or {}
                group = possession.get("group")
                possession_team = {
                    "home team": "home",
                    "away team": "away",
                }.get(group)
                possessing_player = possession.get("player_id")
                frame_rows.append(
                    (
                        frame,
                        timestamp,
                        time_s,
                        int(period),
                        ball_x,
                        ball_y,
                        ball_state,
                        ball_detected,
                        possession_team,
                        str(possessing_player) if possessing_player is not None else None,
                    )
                )
                for position in record.get("player_data") or []:
                    player_id = str(position.get("player_id"))
                    team = player_team.get(player_id)
                    x_raw, y_raw = position.get("x"), position.get("y")
                    if team is None or x_raw is None or y_raw is None:
                        continue
                    x_raw, y_raw = float(x_raw), float(y_raw)
                    if not (x_min <= x_raw <= x_max and y_min <= y_raw <= y_max):
                        continue
                    position_rows.append(
                        (
                            frame,
                            int(period),
                            player_id,
                            team[0],
                            team[1],
                            x_raw + pitch_length / 2.0,
                            y_raw + pitch_width / 2.0,
                            bool(position.get("is_detected")),
                        )
                    )

        frames = pd.DataFrame(
            frame_rows,
            columns=[
                "frame",
                "timestamp",
                "time_s",
                "period",
                "ball_x",
                "ball_y",
                "ball_state",
                "ball_is_detected",
                "possession_team",
                "possessing_player_id",
            ],
        ).drop_duplicates(["period", "frame"], keep="last")
        positions = pd.DataFrame(
            position_rows,
            columns=[
                "frame",
                "period",
                "player_id",
                "team_id",
                "team_group",
                "x",
                "y",
                "is_detected",
            ],
        ).drop_duplicates(["period", "frame", "player_id"], keep="last")
        frames["frame"] = frames["frame"].astype("int32")
        frames["period"] = frames["period"].astype("int8")
        frames["time_s"] = frames["time_s"].astype("float32")
        for coordinate in ("ball_x", "ball_y"):
            frames[coordinate] = frames[coordinate].astype("float32")
        positions["frame"] = positions["frame"].astype("int32")
        positions["period"] = positions["period"].astype("int8")
        positions[["x", "y"]] = positions[["x", "y"]].astype("float32")
        players = pd.DataFrame(player_rows)
        sides = metadata.get("home_team_side") or []
        home_directions = {
            index + 1: direction
            for index, direction in enumerate(sides[:2])
        }
        result = MatchTrackingData(
            match_id=match_id,
            provider="skillcorner_open_data",
            frames=frames.sort_values(["period", "frame"]).reset_index(drop=True),
            player_positions=positions.sort_values(
                ["period", "frame", "player_id"]
            ).reset_index(drop=True),
            players=players,
            pitch_length_m=pitch_length,
            pitch_width_m=pitch_width,
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            home_team_name=metadata["home_team"]["name"],
            away_team_name=metadata["away_team"]["name"],
            home_attacking_direction=home_directions,
            source_paths={"metadata": metadata_path, "tracking": tracking_path},
            metadata={
                "date_time": metadata.get("date_time"),
                "home_team": metadata["home_team"],
                "away_team": metadata["away_team"],
                "match_periods": metadata.get("match_periods"),
                "tracking_frequency_hz": 10,
                "coordinate_origin": "lower_left_after_adapter_conversion",
            },
        )
        result.validate()
        return result
