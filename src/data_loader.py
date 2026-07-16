"""Flexible loader for Metrica-style home and away tracking CSV files."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PitchConfig
from .coordinate_utils import flip_pitch_coordinates, looks_normalized, normalized_to_metres


_FRAME_ALIASES = {"frame", "framenumber", "frameid", "index"}
_TIME_ALIASES = {"time", "times", "timesec", "seconds", "timestamp", "matchtime"}
_PERIOD_ALIASES = {"period", "half", "phase"}


@dataclass(frozen=True)
class TrackingMatch:
    """Standardized home/away tracking tables and their metadata.

    Player columns follow ``<player>_x`` and ``<player>_y``. Coordinates are
    metres from the lower-left corner. The selected attacking team is oriented
    left-to-right in every period.
    """

    home: pd.DataFrame
    away: pd.DataFrame
    home_players: tuple[str, ...]
    away_players: tuple[str, ...]
    pitch_length_m: float
    pitch_width_m: float
    attacking_team: str
    flipped_periods: tuple[object, ...]
    provider: str = "metrica_style_csv"
    match_id: str | None = None
    player_metadata: pd.DataFrame | None = None
    source_metadata: dict[str, object] | None = None

    def team_data(self, team: str) -> pd.DataFrame:
        """Return the standardized table for ``home`` or ``away``."""

        normalized = team.lower()
        if normalized == "home":
            return self.home
        if normalized == "away":
            return self.away
        raise ValueError("team must be 'home' or 'away'")

    def players(self, team: str) -> tuple[str, ...]:
        """Return detected player identifiers for ``home`` or ``away``."""

        normalized = team.lower()
        if normalized == "home":
            return self.home_players
        if normalized == "away":
            return self.away_players
        raise ValueError("team must be 'home' or 'away'")


def _column_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _find_header_row(path: Path, max_rows: int = 10) -> int:
    """Locate a row containing both frame and time labels."""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_index, row in enumerate(csv.reader(handle)):
            keys = {_column_key(cell) for cell in row}
            if keys & _FRAME_ALIASES and keys & _TIME_ALIASES:
                return row_index
            if row_index + 1 >= max_rows:
                break
    raise ValueError(
        f"Could not find a header row containing frame and time in {path}"
    )


def _read_csv(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path).expanduser()
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    return pd.read_csv(csv_path, header=_find_header_row(csv_path), low_memory=False)


def _metadata_column(columns: list[object], aliases: set[str]) -> object | None:
    for column in columns:
        if _column_key(column) in aliases:
            return column
    return None


def _clean_entity_name(value: object) -> str:
    text = re.sub(r"\s+", "_", str(value).strip())
    return re.sub(r"_+", "_", text).strip("_")


def detect_coordinate_columns(
    frame: pd.DataFrame,
) -> dict[str, dict[str, object]]:
    """Detect explicit ``*_x/*_y`` columns and Metrica adjacent x/y pairs."""

    columns = list(frame.columns)
    metadata = {
        column
        for column in columns
        if _column_key(column) in _FRAME_ALIASES | _TIME_ALIASES | _PERIOD_ALIASES
    }
    detected: dict[str, dict[str, object]] = {}

    explicit_patterns = (
        re.compile(r"^(.*?)[\s_.:\-]+([xyXY])(?:\s*\[.*\])?$"),
        re.compile(r"^((?:player|ball|home|away).*?)([xyXY])$", re.IGNORECASE),
    )
    for column in columns:
        if column in metadata or str(column).lower().startswith("unnamed"):
            continue
        match = None
        for pattern in explicit_patterns:
            match = pattern.match(str(column).strip())
            if match:
                break
        if match:
            entity = _clean_entity_name(match.group(1))
            axis = match.group(2).lower()
            if entity:
                detected.setdefault(entity, {})[axis] = column

    for index, column in enumerate(columns[:-1]):
        if column in metadata or str(column).lower().startswith("unnamed"):
            continue
        entity = _clean_entity_name(column)
        if entity in detected and detected[entity]:
            continue
        next_column = columns[index + 1]
        next_is_unnamed = str(next_column).lower().startswith("unnamed")
        entity_key = _column_key(entity)
        plausible_entity = (
            "player" in entity_key
            or "ball" in entity_key
            or re.search(r"\d", entity_key) is not None
        )
        if next_is_unnamed and plausible_entity:
            detected[entity] = {"x": column, "y": next_column}

    return {
        entity: axes
        for entity, axes in detected.items()
        if "x" in axes and "y" in axes
    }


def _standardize_tracking(
    raw: pd.DataFrame,
    pitch: PitchConfig,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    columns = list(raw.columns)
    frame_column = _metadata_column(columns, _FRAME_ALIASES)
    time_column = _metadata_column(columns, _TIME_ALIASES)
    period_column = _metadata_column(columns, _PERIOD_ALIASES)
    if frame_column is None or time_column is None:
        raise ValueError("tracking data must contain frame and time columns")

    coordinates = detect_coordinate_columns(raw)
    if not coordinates:
        raise ValueError("no complete player or ball coordinate pairs were detected")

    standardized = pd.DataFrame(
        {
            "frame": pd.to_numeric(raw[frame_column], errors="coerce"),
            "time_s": pd.to_numeric(raw[time_column], errors="coerce"),
            "period": (
                pd.to_numeric(raw[period_column], errors="coerce")
                if period_column is not None
                else 1
            ),
        }
    )
    standardized = standardized.loc[
        standardized["frame"].notna() & standardized["time_s"].notna()
    ].copy()
    if standardized.empty:
        raise ValueError("tracking data contains no valid frame/time rows")
    raw = raw.loc[standardized.index]
    standardized["period"] = standardized["period"].fillna(1)

    players: list[str] = []
    coordinate_names: list[str] = []
    for entity, axes in coordinates.items():
        canonical = "ball" if _column_key(entity).startswith("ball") else entity
        standardized[f"{canonical}_x"] = pd.to_numeric(
            raw[axes["x"]], errors="coerce"
        ).to_numpy()
        standardized[f"{canonical}_y"] = pd.to_numeric(
            raw[axes["y"]], errors="coerce"
        ).to_numpy()
        coordinate_names.extend([f"{canonical}_x", f"{canonical}_y"])
        if canonical != "ball":
            players.append(canonical)

    coordinate_arrays = [standardized[name].to_numpy() for name in coordinate_names]
    is_normalized = (
        pitch.normalized_coordinates
        if pitch.normalized_coordinates is not None
        else looks_normalized(*coordinate_arrays)
    )
    if is_normalized:
        for entity in [*players, "ball"]:
            x_column, y_column = f"{entity}_x", f"{entity}_y"
            if x_column in standardized and y_column in standardized:
                standardized[x_column], standardized[y_column] = normalized_to_metres(
                    standardized[x_column],
                    standardized[y_column],
                    pitch.length_m,
                    pitch.width_m,
                )

    standardized = standardized.sort_values(["period", "frame"]).reset_index(drop=True)
    return standardized, tuple(dict.fromkeys(players))


def _team_centroid_x(table: pd.DataFrame, players: tuple[str, ...]) -> pd.Series:
    x_columns = [f"{player}_x" for player in players]
    return table[x_columns].median(axis=1, skipna=True)


def _flip_period(
    table: pd.DataFrame,
    period: object,
    pitch: PitchConfig,
) -> pd.DataFrame:
    result = table.copy()
    rows = result["period"] == period
    x_columns = [column for column in result if column.endswith("_x")]
    for x_column in x_columns:
        y_column = f"{x_column[:-2]}_y"
        if y_column in result:
            flipped_x, flipped_y = flip_pitch_coordinates(
                result.loc[rows, x_column],
                result.loc[rows, y_column],
                pitch.length_m,
                pitch.width_m,
            )
            result.loc[rows, x_column] = flipped_x
            result.loc[rows, y_column] = flipped_y
    return result


def load_match(
    home_path: str | Path,
    away_path: str | Path,
    attacking_team: str,
    pitch: PitchConfig | None = None,
) -> TrackingMatch:
    """Load and standardize a pair of home/away Metrica-style CSV files."""

    pitch = pitch or PitchConfig()
    team = attacking_team.lower()
    if team not in {"home", "away"}:
        raise ValueError("attacking_team must be 'home' or 'away'")
    home, home_players = _standardize_tracking(_read_csv(home_path), pitch)
    away, away_players = _standardize_tracking(_read_csv(away_path), pitch)
    selected = home if team == "home" else away
    selected_players = home_players if team == "home" else away_players

    flipped_periods: list[object] = []
    centroids = _team_centroid_x(selected, selected_players)
    for period in selected["period"].drop_duplicates():
        rows = selected["period"] == period
        median_centroid = centroids.loc[rows].median()
        if np.isfinite(median_centroid) and median_centroid > pitch.length_m / 2.0:
            home = _flip_period(home, period, pitch)
            away = _flip_period(away, period, pitch)
            flipped_periods.append(period)

    return TrackingMatch(
        home=home,
        away=away,
        home_players=home_players,
        away_players=away_players,
        pitch_length_m=pitch.length_m,
        pitch_width_m=pitch.width_m,
        attacking_team=team,
        flipped_periods=tuple(flipped_periods),
    )


def resolve_player_name(requested: str, players: tuple[str, ...]) -> str:
    """Resolve a player identifier case-insensitively with punctuation tolerance."""

    requested_key = _column_key(requested)
    matches = [player for player in players if _column_key(player) == requested_key]
    if len(matches) == 1:
        return matches[0]
    available = ", ".join(players)
    raise ValueError(f"player {requested!r} not found; available players: {available}")
