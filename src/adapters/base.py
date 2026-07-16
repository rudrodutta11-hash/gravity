"""Provider-independent tracking adapter contract and internal format."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data_loader import TrackingMatch


FRAME_COLUMNS = (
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
)

POSITION_COLUMNS = (
    "frame",
    "period",
    "player_id",
    "team_id",
    "team_group",
    "x",
    "y",
    "is_detected",
)


class TrackingDataAdapter(ABC):
    """Contract for converting provider data into the internal format."""

    @abstractmethod
    def load_match(self, match_id: str) -> "MatchTrackingData":
        """Load one match without leaking provider schema into the model."""


@dataclass(frozen=True)
class MatchTrackingData:
    """Provider-independent long-form tracking representation.

    Coordinates are metres from the lower-left pitch corner before the selected
    team's attacking direction is standardized.
    """

    match_id: str
    provider: str
    frames: pd.DataFrame
    player_positions: pd.DataFrame
    players: pd.DataFrame
    pitch_length_m: float
    pitch_width_m: float
    home_team_id: str
    away_team_id: str
    home_team_name: str
    away_team_name: str
    home_attacking_direction: dict[int, str]
    source_paths: dict[str, Path] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate required fields and coordinate/team consistency."""

        missing_frames = set(FRAME_COLUMNS) - set(self.frames.columns)
        missing_positions = set(POSITION_COLUMNS) - set(
            self.player_positions.columns
        )
        if missing_frames:
            raise ValueError(f"standard frame data is missing: {sorted(missing_frames)}")
        if missing_positions:
            raise ValueError(
                f"standard player-position data is missing: {sorted(missing_positions)}"
            )
        if not set(self.player_positions["team_group"].dropna().unique()) <= {
            "home",
            "away",
        }:
            raise ValueError("team_group must contain only home or away")
        if self.frames.duplicated(["period", "frame"]).any():
            raise ValueError("frame data must be unique by period and frame")

    def player_record(self, player_id: str | int) -> pd.Series:
        """Return one metadata row for a provider player ID."""

        key = str(player_id)
        candidates = self.players.loc[self.players["player_id"].astype(str) == key]
        if len(candidates) != 1:
            available = ", ".join(self.players["player_id"].astype(str))
            raise ValueError(f"player_id {key!r} not found uniquely; available: {available}")
        return candidates.iloc[0]

    def resolve_player(self, player: str | int) -> pd.Series:
        """Resolve an exact provider ID, full name, short name, or shirt number."""

        query = str(player).strip()
        id_matches = self.players.loc[
            self.players["player_id"].astype(str).str.casefold() == query.casefold()
        ]
        if len(id_matches) == 1:
            return id_matches.iloc[0]
        name_matches = pd.Series(False, index=self.players.index)
        for column in ("player_name", "short_name"):
            if column in self.players:
                name_matches |= (
                    self.players[column].fillna("").astype(str).str.casefold()
                    == query.casefold()
                )
        if "shirt_number" in self.players and query.isdigit():
            name_matches |= self.players["shirt_number"].astype("Int64").astype(str) == query
        candidates = self.players.loc[name_matches]
        if len(candidates) == 1:
            return candidates.iloc[0]
        if candidates.empty:
            sample = ", ".join(
                f"{row.player_id} ({row.short_name or row.player_name})"
                for row in self.players.head(12).itertuples()
            )
            raise ValueError(f"player {query!r} was not found; examples: {sample}")
        ids = ", ".join(candidates["player_id"].astype(str))
        raise ValueError(f"player {query!r} is ambiguous; matching IDs: {ids}")

    def to_tracking_match(self, attacking_team: str) -> TrackingMatch:
        """Pivot long data and orient the selected team left-to-right."""

        self.validate()
        team = attacking_team.casefold()
        if team not in {"home", "away"}:
            raise ValueError("attacking_team must be home or away")
        frames = self.frames.copy()
        positions = self.player_positions.copy()
        flipped_periods: list[int] = []
        for period in sorted(frames["period"].dropna().astype(int).unique()):
            home_direction = self.home_attacking_direction.get(period)
            selected_direction = (
                home_direction
                if team == "home"
                else {
                    "left_to_right": "right_to_left",
                    "right_to_left": "left_to_right",
                }.get(home_direction or "")
            )
            if selected_direction == "right_to_left":
                position_rows = positions["period"] == period
                positions.loc[position_rows, "x"] = (
                    self.pitch_length_m - positions.loc[position_rows, "x"]
                )
                positions.loc[position_rows, "y"] = (
                    self.pitch_width_m - positions.loc[position_rows, "y"]
                )
                frame_rows = frames["period"] == period
                frames.loc[frame_rows, "ball_x"] = (
                    self.pitch_length_m - frames.loc[frame_rows, "ball_x"]
                )
                frames.loc[frame_rows, "ball_y"] = (
                    self.pitch_width_m - frames.loc[frame_rows, "ball_y"]
                )
                flipped_periods.append(period)

        def pivot_group(group: str) -> tuple[pd.DataFrame, tuple[str, ...]]:
            group_positions = positions.loc[positions["team_group"] == group].copy()
            observed = set(group_positions["player_id"].astype(str).unique())
            metadata_players = self.players.loc[
                (self.players["team_group"] == group)
                & (self.players["player_id"].astype(str).isin(observed)),
                "player_id",
            ].astype(str)
            players = tuple(metadata_players.drop_duplicates())
            base = frames.copy()
            for value, suffix in (("x", "x"), ("y", "y"), ("is_detected", "is_detected")):
                pivot = group_positions.pivot_table(
                    index=["period", "frame"],
                    columns="player_id",
                    values=value,
                    aggfunc="last",
                )
                pivot.columns = [f"{str(column)}_{suffix}" for column in pivot.columns]
                base = base.merge(
                    pivot.reset_index(),
                    on=["period", "frame"],
                    how="left",
                    validate="one_to_one",
                )
            return base.sort_values(["period", "frame"]).reset_index(drop=True), players

        home, home_players = pivot_group("home")
        away, away_players = pivot_group("away")
        return TrackingMatch(
            home=home,
            away=away,
            home_players=home_players,
            away_players=away_players,
            pitch_length_m=self.pitch_length_m,
            pitch_width_m=self.pitch_width_m,
            attacking_team=team,
            flipped_periods=tuple(flipped_periods),
            provider=self.provider,
            match_id=self.match_id,
            player_metadata=self.players.copy(),
            source_metadata=self.metadata.copy(),
        )
