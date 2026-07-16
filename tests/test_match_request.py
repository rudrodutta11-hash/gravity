"""Tests for local match and player resolution."""

from pathlib import Path

import pytest

from src.match_request import LocalMatchResolver, MatchRequest, MatchUnavailableError


PROJECT = Path(__file__).resolve().parents[1]


def test_catalogue_resolves_match_and_player_alias() -> None:
    resolver = LocalMatchResolver(PROJECT / "data/catalogue.csv")
    request = MatchRequest(
        player_name="Home 10",
        team="Home",
        opponent="Away",
        match_date="2026-07-15",
        competition="Synthetic validation",
    )
    match = resolver.resolve_match(request)
    side = resolver.resolve_team_side(request.team, match)
    player = resolver.resolve_player(request.player_name, side, match)
    assert match.match_id == "synthetic_demo"
    assert side == "home"
    assert player == "Player10"


def test_unavailable_match_is_explicit() -> None:
    resolver = LocalMatchResolver(PROJECT / "data/catalogue.csv")
    with pytest.raises(MatchUnavailableError, match="no result was fabricated"):
        resolver.resolve_match(
            MatchRequest(
                player_name="Nobody",
                team="Barcelona",
                opponent="Real Madrid",
                match_date="2099-01-01",
            )
        )

