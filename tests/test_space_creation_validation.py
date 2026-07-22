from __future__ import annotations

import numpy as np
import pandas as pd

from src.space_creation_validation import (
    PRIMARY_SPACE_OUTCOMES,
    SpaceCreationValidationConfig,
    classify_space_evidence,
    defender_reallocation_score,
    finalize_space_rows,
    fit_space_models,
    matched_context_comparison,
    measurable_space_created,
    movement_away_from_prior_responsibility,
    passing_lane_openness,
)


def test_passing_lane_openness_uses_interior_obstruction() -> None:
    blocked = passing_lane_openness((0.0, 0.0), (10.0, 0.0), [(5.0, 1.0)])
    clear = passing_lane_openness((0.0, 0.0), (10.0, 0.0), [(5.0, 8.0)])
    endpoint_only = passing_lane_openness((0.0, 0.0), (10.0, 0.0), [(0.1, 0.0)])
    assert blocked == 1.0
    assert clear == 8.0
    assert endpoint_only == 15.0


def test_movement_away_from_prior_teammate_is_directional() -> None:
    assert movement_away_from_prior_responsibility((2, 0), (4, 0), (0, 0)) == 2.0
    assert movement_away_from_prior_responsibility((2, 0), (1, 0), (0, 0)) == -1.0


def test_reallocation_score_increases_with_complete_sequence() -> None:
    weak = defender_reallocation_score(0.0, 0.0, 0.0, False, 1.0)
    strong = defender_reallocation_score(2.0, 2.0, 2.0, True, 1.0)
    low_confidence = defender_reallocation_score(2.0, 2.0, 2.0, True, 0.5)
    assert weak == 0.0
    assert strong == 1.0
    assert low_confidence == 0.5


def test_space_creation_requires_attributed_contributor_and_persistence() -> None:
    assert measurable_space_created(1.0, 0.5, 0.0, 0.0, True)
    assert not measurable_space_created(1.0, 0.1, 0.0, 0.0, True)
    assert not measurable_space_created(2.0, 2.0, 1.0, 2.0, False)


def _minimal_teammate(uid: str, player: str = "1") -> dict[str, object]:
    return {
        "involvement_uid": uid,
        "match_id": "m",
        "team": "home",
        "selected_player_id": player,
        "selected_player": player,
        "position_group": "Forward",
        "period": 1,
        "start_frame": 1,
        "end_frame": 2,
        "peak_frame": 2,
        "teammate_id": "9",
        "nearest_defender_gain_m": 1.0,
        "persistent_nearest_defender_gain_m": 0.5,
        "density_5m_reduction": 0.0,
        "passing_lane_openness_gain_m": 0.0,
        "space_exploited": False,
    }


def _minimal_involvement(uid: str, player: str = "1", gravity: float = 1.0) -> dict[str, object]:
    return {
        "involvement_uid": uid,
        "match_id": "m",
        "team": "home",
        "player_id": player,
        "involvement_state": "off_ball",
        "mean_raw_gravity": gravity,
    }


def test_overlap_attribution_is_divided_and_documented() -> None:
    teammates = pd.DataFrame([_minimal_teammate("a", "1"), _minimal_teammate("b", "2")])
    links = pd.DataFrame(
        [
            {
                "involvement_uid": uid,
                "match_id": "m",
                "team": "home",
                "selected_player_id": player,
                "period": 1,
                "peak_frame": 2,
                "contributing_defender_id": "d",
                "affected_teammate_id": "9",
                "prior_responsibility_type": "teammate",
                "prior_responsibility_zone": "centre_middle_third",
                "prior_responsibility_distance_m": 4.0,
                "raw_reallocation_score": 0.8,
            }
            for uid, player in (("a", "1"), ("b", "2"))
        ]
    )
    output, adjusted_links, _ = finalize_space_rows(
        teammates,
        links,
        pd.DataFrame([_minimal_involvement("a", "1", 2.0), _minimal_involvement("b", "2", 1.0)]),
    )
    assert np.allclose(adjusted_links["attributed_reallocation_score"], 0.4)
    assert output["maximum_overlap_attribution"].eq(2).all()
    assert output["contributor_link_details"].str.contains("overlap_attribution_count").all()


def _synthetic_involvements(effect: float, seed: int = 5, n: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gravity = rng.normal(size=n)
    match_number = np.arange(n) % 10
    latent = effect * gravity + rng.normal(scale=0.8, size=n)
    probability = 1.0 / (1.0 + np.exp(-(effect * gravity)))
    table = pd.DataFrame(
        {
            "involvement_uid": [f"i{index}" for index in range(n)],
            "match_id": match_number.astype(str),
            "team": np.where(np.arange(n) % 2, "home", "away"),
            "player_id": (np.arange(n) % 40).astype(str),
            "position_group": np.where(np.arange(n) % 3, "Forward", "Midfielder"),
            "involvement_state": np.where(np.arange(n) % 2, "on_ball", "off_ball"),
            "transition_phase": rng.random(n) < 0.2,
            "set_piece": rng.random(n) < 0.1,
            "stationary_marking": rng.random(n) < 0.15,
            "rapid_closing": rng.random(n) < 0.3,
            "selected_player_x": rng.uniform(20, 100, n),
            "selected_player_y": rng.uniform(0, 68, n),
            "ball_x": rng.uniform(20, 100, n),
            "ball_y": rng.uniform(0, 68, n),
            "local_defensive_density_8m": rng.integers(0, 5, n),
            "mean_data_confidence": rng.uniform(0.65, 1.0, n),
            "duration_s": rng.uniform(0.5, 5.0, n),
            "team_possession_strength": rng.uniform(0.4, 0.6, n),
            "mean_raw_gravity": gravity + 3.0,
            "gravity_z": gravity,
            "gravity_group": np.where(gravity <= np.quantile(gravity, 0.25), "bottom", np.where(gravity > np.quantile(gravity, 0.75), "top", "middle")),
            "possession_key": [f"p{index // 2}" for index in range(n)],
            "max_teammate_nearest_defender_gain_m": latent,
            "mean_teammate_density_5m_reduction": 0.4 * latent + rng.normal(scale=0.3, size=n),
            "defender_reallocation_score": 0.5 * latent + rng.normal(scale=0.2, size=n),
            "max_passing_lane_openness_gain_m": 0.7 * latent + rng.normal(scale=0.5, size=n),
            "measurable_teammate_space_created": rng.random(n) < probability,
            "space_exploited": rng.random(n) < 0.2,
        }
    )
    return table


def test_known_positive_effect_recovers_positive_controlled_coefficients() -> None:
    models = fit_space_models(
        _synthetic_involvements(0.8),
        SpaceCreationValidationConfig(bootstrap_iterations=100),
    )
    controlled = models.loc[models["model"].eq("controlled")]
    assert set(controlled["outcome"]) == set(PRIMARY_SPACE_OUTCOMES)
    assert controlled["coefficient"].gt(0).all()
    assert controlled["p_value_adjusted_bh"].lt(0.05).all()


def test_no_effect_data_has_no_systematic_controlled_relationship() -> None:
    models = fit_space_models(
        _synthetic_involvements(0.0, seed=23),
        SpaceCreationValidationConfig(bootstrap_iterations=100),
    )
    controlled = models.loc[models["model"].eq("controlled")]
    assert controlled["p_value_adjusted_bh"].lt(0.05).sum() <= 1
    assert controlled["coefficient"].abs().max() < 0.15


def test_matching_never_crosses_match_team_or_state() -> None:
    table = _synthetic_involvements(0.5, n=800)
    matched = matched_context_comparison(table)
    lookup = table.set_index("involvement_uid")
    assert not matched.empty
    for row in matched.itertuples(index=False):
        high = lookup.loc[row.high_involvement_uid]
        low = lookup.loc[row.low_involvement_uid]
        assert (high.match_id, high.team, high.involvement_state) == (
            low.match_id,
            low.team,
            low.involvement_state,
        )


def _primary_table(kind: str) -> pd.DataFrame:
    positive = kind == "positive"
    rows = []
    for outcome in PRIMARY_SPACE_OUTCOMES:
        rows.append(
            {
                "outcome": outcome,
                "controlled_coefficient": 0.3 if positive else -0.01,
                "controlled_ci_low": 0.1 if positive else -0.1,
                "p_value_adjusted_bh": 0.01 if positive else 0.8,
                "open_play_coefficient": 0.25 if positive else -0.01,
                "sign_stability": 1.0 if positive else 0.5,
                "matched_ci_low": 0.05 if positive else -0.1,
            }
        )
    return pd.DataFrame(rows)


def test_evidence_classification_is_predeclared_and_conservative() -> None:
    sample = _synthetic_involvements(0.5)
    assert classify_space_evidence(_primary_table("positive"), sample) == "provisional_support"
    assert classify_space_evidence(_primary_table("null"), sample) == "null"
    mixed = _primary_table("positive")
    mixed.loc[mixed.index[1:], ["p_value_adjusted_bh", "matched_ci_low"]] = [0.2, -0.1]
    assert classify_space_evidence(mixed, sample) == "mixed"
    assert classify_space_evidence(_primary_table("positive"), sample.head(100)) == "insufficient_sample"
