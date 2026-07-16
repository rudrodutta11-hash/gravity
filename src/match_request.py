"""Local match, player, and tiered data-source resolution."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from .config import AnalysisConfig
from .data_loader import load_match
from .expected_attention import LearnedExpectedGravityModel
from .gravity import AnalysisResult, analyse_player


@dataclass(frozen=True)
class MatchRequest:
    """Natural match request plus optional user-provided source paths."""

    player_name: str
    team: str
    opponent: str | None = None
    match_date: str | None = None
    competition: str | None = None
    season: str | None = None
    match_id: str | None = None
    data_path: str | None = None
    video_path: str | None = None
    timestamps_path: str | None = None


@dataclass(frozen=True)
class ResolvedMatch:
    match_id: str
    match_date: str | None
    competition: str | None
    home_team: str
    away_team: str
    data_type: str
    home_tracking_path: Path | None
    away_tracking_path: Path | None
    events_path: Path | None
    video_path: Path | None
    player_metadata_path: Path | None
    coordinate_format: str | None
    notes: str | None


@dataclass(frozen=True)
class MatchAnalysis:
    """Resolved source context and calculated tracking analysis."""

    request: MatchRequest
    resolved_match: ResolvedMatch
    resolved_player_id: str
    team_side: str
    data_source_used: str
    data_quality_level: str
    result: AnalysisResult


class MatchResolutionError(ValueError):
    """Base class for clear local resolution failures."""


class MatchUnavailableError(MatchResolutionError):
    """Raised when no suitable local data is available."""


class AmbiguousMatchError(MatchResolutionError):
    """Raised when a request matches multiple catalogue entries."""


class AmbiguousPlayerError(MatchResolutionError):
    """Raised when metadata cannot identify one player."""


def _key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _matches(requested: str, candidate: object, threshold: float = 0.80) -> bool:
    requested_key = _key(requested)
    candidate_key = _key(candidate)
    if not requested_key or not candidate_key:
        return False
    return requested_key == candidate_key or SequenceMatcher(
        None, requested_key, candidate_key
    ).ratio() >= threshold


def _optional_path(base: Path, value: object) -> Path | None:
    if pd.isna(value) or not str(value).strip():
        return None
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


class LocalMatchResolver:
    """Resolve requests only against a user-controlled local catalogue."""

    def __init__(self, catalogue_path: str | Path = "data/catalogue.csv") -> None:
        self.catalogue_path = Path(catalogue_path).expanduser().resolve()

    def _read(self) -> pd.DataFrame:
        if not self.catalogue_path.exists():
            raise MatchUnavailableError(
                f"local catalogue not found at {self.catalogue_path}; provide tracking CSVs "
                "or create/register a catalogue entry"
            )
        catalogue = pd.read_csv(self.catalogue_path, dtype=str).fillna("")
        required = {"match_id", "home_team", "away_team", "data_type"}
        missing = required - set(catalogue.columns)
        if missing:
            raise MatchResolutionError(
                f"catalogue is missing required columns: {sorted(missing)}"
            )
        return catalogue

    def resolve_match(self, request: MatchRequest) -> ResolvedMatch:
        catalogue = self._read()
        if request.match_id:
            candidates = catalogue.loc[
                catalogue["match_id"].map(_key) == _key(request.match_id)
            ]
        else:
            candidates = catalogue.copy()
            if request.match_date and "match_date" in candidates:
                candidates = candidates.loc[
                    candidates["match_date"].astype(str) == request.match_date
                ]
            if request.competition and "competition" in candidates:
                candidates = candidates.loc[
                    candidates["competition"].map(
                        lambda value: _matches(request.competition or "", value)
                    )
                ]
            if request.season and "season" in candidates:
                candidates = candidates.loc[
                    candidates["season"].map(_key) == _key(request.season)
                ]
            if request.team:
                candidates = candidates.loc[
                    candidates.apply(
                        lambda row: _matches(request.team, row["home_team"])
                        or _matches(request.team, row["away_team"]),
                        axis=1,
                    )
                ]
            if request.opponent:
                candidates = candidates.loc[
                    candidates.apply(
                        lambda row: _matches(request.opponent or "", row["home_team"])
                        or _matches(request.opponent or "", row["away_team"]),
                        axis=1,
                    )
                ]
        if candidates.empty:
            raise MatchUnavailableError(
                "no local catalogue match satisfies the request; no result was fabricated. "
                "Register legal tracking data, provide a data directory, or supply a supported source."
            )
        if len(candidates) > 1:
            ids = ", ".join(candidates["match_id"].astype(str))
            raise AmbiguousMatchError(
                f"request is ambiguous across catalogue matches: {ids}; add match_id, date, or competition"
            )
        row = candidates.iloc[0]
        base = self.catalogue_path.parent
        return ResolvedMatch(
            match_id=str(row["match_id"]),
            match_date=str(row.get("match_date", "")) or None,
            competition=str(row.get("competition", "")) or None,
            home_team=str(row["home_team"]),
            away_team=str(row["away_team"]),
            data_type=str(row["data_type"]),
            home_tracking_path=_optional_path(base, row.get("home_tracking_path", "")),
            away_tracking_path=_optional_path(base, row.get("away_tracking_path", "")),
            events_path=_optional_path(base, row.get("events_path", "")),
            video_path=_optional_path(base, row.get("video_path", "")),
            player_metadata_path=_optional_path(base, row.get("player_metadata_path", "")),
            coordinate_format=str(row.get("coordinate_format", "")) or None,
            notes=str(row.get("notes", "")) or None,
        )

    def resolve_team_side(self, requested_team: str, match: ResolvedMatch) -> str:
        if requested_team.casefold() in {"home", "away"}:
            return requested_team.casefold()
        home_match = _matches(requested_team, match.home_team)
        away_match = _matches(requested_team, match.away_team)
        if home_match == away_match:
            raise MatchResolutionError(
                f"could not uniquely map team {requested_team!r} to {match.home_team} or {match.away_team}"
            )
        return "home" if home_match else "away"

    def resolve_player(
        self,
        requested_player: str,
        team_side: str,
        match: ResolvedMatch,
    ) -> str:
        if match.player_metadata_path is None:
            return requested_player
        if not match.player_metadata_path.exists():
            raise MatchUnavailableError(
                f"player metadata file is missing: {match.player_metadata_path}"
            )
        players = pd.read_csv(match.player_metadata_path, dtype=str).fillna("")
        if "match_id" in players:
            players = players.loc[players["match_id"].map(_key) == _key(match.match_id)]
        if "team" in players:
            team_name = match.home_team if team_side == "home" else match.away_team
            players = players.loc[
                players["team"].map(
                    lambda value: _matches(team_side, value) or _matches(team_name, value)
                )
            ]

        def player_values(row: pd.Series) -> list[object]:
            return [
                row.get("player_id", ""),
                row.get("player_name", ""),
                row.get("tracking_column_prefix", ""),
                *str(row.get("aliases", "")).split("|"),
            ]

        def exact_player_match(row: pd.Series) -> bool:
            return any(
                _key(requested_player) == _key(value)
                for value in player_values(row)
                if _key(value)
            )

        def fuzzy_player_match(row: pd.Series) -> bool:
            return any(
                _matches(requested_player, value, 0.88)
                for value in player_values(row)
            )

        exact = players.loc[players.apply(exact_player_match, axis=1)]
        candidates = (
            exact
            if not exact.empty
            else players.loc[players.apply(fuzzy_player_match, axis=1)]
        )
        if candidates.empty:
            available = ", ".join(players.get("player_name", players.get("player_id", [])))
            raise MatchUnavailableError(
                f"player {requested_player!r} not found in local metadata; available: {available}"
            )
        if len(candidates) > 1:
            names = ", ".join(candidates.get("player_name", candidates["player_id"]))
            raise AmbiguousPlayerError(
                f"player request is ambiguous: {names}; provide a player ID or more exact name"
            )
        row = candidates.iloc[0]
        return str(row.get("tracking_column_prefix") or row.get("player_id"))


def _tracking_pair_from_directory(directory: Path) -> tuple[Path, Path]:
    csv_files = list(directory.rglob("*.csv"))
    home = [path for path in csv_files if "home" in path.name.casefold()]
    away = [path for path in csv_files if "away" in path.name.casefold()]
    if len(home) != 1 or len(away) != 1:
        raise MatchUnavailableError(
            "data_path must contain exactly one home and one away tracking CSV whose filenames include tracking/home or tracking/away"
        )
    return home[0], away[0]


def analyse_match(
    player_name: str,
    team: str,
    opponent: str | None = None,
    match_date: str | None = None,
    competition: str | None = None,
    season: str | None = None,
    match_id: str | None = None,
    data_path: str | None = None,
    video_path: str | None = None,
    timestamps_path: str | None = None,
    catalogue_path: str | Path = "data/catalogue.csv",
    config: AnalysisConfig | None = None,
    involvement_filter: str = "attacking-phase",
    expected_model: LearnedExpectedGravityModel | None = None,
) -> MatchAnalysis:
    """Resolve a local request, select the supported source tier, and analyse."""

    request = MatchRequest(
        player_name=player_name,
        team=team,
        opponent=opponent,
        match_date=match_date,
        competition=competition,
        season=season,
        match_id=match_id,
        data_path=data_path,
        video_path=video_path,
        timestamps_path=timestamps_path,
    )
    resolver = LocalMatchResolver(catalogue_path)
    if data_path:
        directory = Path(data_path).expanduser().resolve()
        if not directory.is_dir():
            raise MatchUnavailableError(
                "data_path currently supports a directory containing paired home/away tracking CSVs"
            )
        home_path, away_path = _tracking_pair_from_directory(directory)
        resolved = ResolvedMatch(
            match_id=match_id or directory.name,
            match_date=match_date,
            competition=competition,
            home_team="home",
            away_team="away",
            data_type="continuous_tracking",
            home_tracking_path=home_path,
            away_tracking_path=away_path,
            events_path=None,
            video_path=None,
            player_metadata_path=None,
            coordinate_format=None,
            notes="Direct user-provided tracking directory",
        )
    elif video_path or timestamps_path:
        resolved = ResolvedMatch(
            match_id=match_id or "user_provided_media",
            match_date=match_date,
            competition=competition,
            home_team=team,
            away_team=opponent or "opponent",
            data_type=("video" if video_path else "manual_timestamps"),
            home_tracking_path=None,
            away_tracking_path=None,
            events_path=None,
            video_path=(Path(video_path).expanduser().resolve() if video_path else None),
            player_metadata_path=None,
            coordinate_format=None,
            notes="Direct user-provided media or observations",
        )
    else:
        resolved = resolver.resolve_match(request)

    source_type = _key(resolved.data_type)
    if source_type not in {"tracking", "continuoustracking", "metricatracking"}:
        if source_type in {"event", "events", "event360", "statsbomb360"}:
            label = "Event-Level Gravity"
            needed = "Phase C event/freeze-frame adapter"
        elif resolved.video_path or video_path:
            label = "Video-Estimated Gravity"
            needed = "video plus selected timestamps/clips and the Phase D video adapter"
        elif timestamps_path:
            label = "Manually Estimated Gravity"
            needed = "the Phase D manual-observation adapter"
        else:
            label = "Football Gravity"
            needed = "paired tracking CSVs, supported event freeze frames, or user-provided video/timestamps"
        raise MatchUnavailableError(
            f"{label} cannot yet be calculated from this entry; missing capability/input: {needed}. "
            "No coordinates or results were invented."
        )
    if resolved.home_tracking_path is None or resolved.away_tracking_path is None:
        raise MatchUnavailableError(
            "continuous tracking entry is missing home_tracking_path or away_tracking_path"
        )
    team_side = resolver.resolve_team_side(team, resolved)
    player_id = resolver.resolve_player(player_name, team_side, resolved)
    config = config or AnalysisConfig()
    tracking = load_match(
        resolved.home_tracking_path,
        resolved.away_tracking_path,
        team_side,
        config.pitch,
    )
    result = analyse_player(
        tracking,
        team_side,
        player_id,
        config,
        involvement_filter,
        expected_model,
    )
    return MatchAnalysis(
        request=request,
        resolved_match=resolved,
        resolved_player_id=player_id,
        team_side=team_side,
        data_source_used="Tier 1 — continuous tracking data",
        data_quality_level="High spatial coverage; quality still depends on source tracking accuracy",
        result=result,
    )
