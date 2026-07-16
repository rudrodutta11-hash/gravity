"""Deterministic behavioural scenarios for model validation and regression tests."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import TrackingMatch
from .gravity import AnalysisResult, analyse_player


SCENARIO_LABELS = {
    "non_attacking": "Non-attacking state",
    "harmless_deep": "Harmless deep possession",
    "no_reaction": "No defensive reaction",
    "single_close": "Single defender closes",
    "multi_collapse": "Multiple defenders collapse",
    "toward_ball": "Defender moves toward ball, not player",
    "block_shift": "Whole defensive block shifts",
    "leaves_structure": "Defender leaves structure",
    "far_side_pin": "Far-side winger pins full-back",
    "irrelevant_player": "Player irrelevant to attack",
    "crowded_box": "Crowded penalty area",
    "exceptional_box": "Exceptional penalty-area reaction",
}


@dataclass(frozen=True)
class ValidationRun:
    """Synthetic results, assertions, and compact metrics table."""

    results: dict[str, AnalysisResult]
    table: pd.DataFrame
    assertions: pd.DataFrame

    @property
    def passed(self) -> bool:
        return bool(self.assertions["passed"].all())


def build_scenario(kind: str) -> AnalysisResult:
    """Run one eight-second, 10 Hz synthetic football situation."""

    if kind not in SCENARIO_LABELS:
        raise ValueError(f"unknown synthetic scenario: {kind}")
    n = 80
    time_s = np.arange(n, dtype=float) / 10.0
    p = np.linspace(0.0, 1.0, n)
    attacker_x = np.full(n, 70.0)
    attacker_y = np.full(n, 34.0)
    ball_x = attacker_x.copy()
    ball_y = attacker_y.copy()
    possession_team = np.full(n, "home", dtype=object)
    possessing_player = np.full(n, "P10", dtype=object)
    d1x, d1y = np.full(n, 100.0), np.full(n, 4.0)
    d2x, d2y = np.full(n, 100.0), np.full(n, 64.0)
    d3x, d3y = np.full(n, 104.0), np.full(n, 34.0)

    if kind == "non_attacking":
        possession_team[:] = "away"
        possessing_player[:] = "D1"
    elif kind == "harmless_deep":
        attacker_x[:] = 15.0
        ball_x[:] = 15.0
    elif kind == "single_close":
        d1x, d1y = 79.0 - 7.0 * p, np.full(n, 34.0)
    elif kind == "multi_collapse":
        d1x, d1y = 81.0 - 9.0 * p, np.full(n, 34.0)
        d2x, d2y = 80.0 - 9.0 * p, 44.0 - 9.0 * p
    elif kind == "toward_ball":
        attacker_x[:] = 65.0
        ball_x[:] = 80.0
        ball_y[:] = 50.0
        possessing_player[:] = "P8"
        d1x, d1y = 90.0 - 9.0 * p, np.full(n, 50.0)
        d2x, d2y = np.full(n, 91.0), np.full(n, 41.0)
    elif kind == "block_shift":
        d1x, d1y = 84.0 - 5.0 * p, np.full(n, 34.0)
        d2x, d2y = 87.0 - 5.0 * p, np.full(n, 44.0)
        d3x, d3y = 89.0 - 5.0 * p, np.full(n, 23.0)
    elif kind == "leaves_structure":
        d1x, d1y = 86.0 - 13.0 * p, 50.0 - 14.0 * p
        d2x, d2y = np.full(n, 88.0), np.full(n, 46.0)
        d3x, d3y = np.full(n, 89.0), np.full(n, 22.0)
    elif kind == "far_side_pin":
        attacker_x[:] = 80.0
        attacker_y[:] = 56.0
        ball_x[:] = 71.0
        ball_y[:] = 15.0
        possessing_player[:] = "P8"
        d1x, d1y = 87.0 - 2.0 * p, np.full(n, 56.0)
    elif kind == "irrelevant_player":
        attacker_x[:] = 43.0
        attacker_y[:] = 61.0
        ball_x[:] = 80.0
        ball_y[:] = 12.0
        possessing_player[:] = "P8"
    elif kind == "crowded_box":
        attacker_x[:] = 95.0
        ball_x[:] = 95.0
        d1x, d1y = np.full(n, 97.0), np.full(n, 32.0)
        d2x, d2y = np.full(n, 99.0), np.full(n, 36.0)
        d3x, d3y = np.full(n, 92.0), np.full(n, 34.0)
    elif kind == "exceptional_box":
        attacker_x[:] = 95.0
        ball_x[:] = 95.0
        d1x, d1y = 103.0 - 6.0 * p, 28.0 + 4.0 * p
        d2x, d2y = 104.0 - 5.0 * p, 42.0 - 6.0 * p
        d3x, d3y = 88.0 + 4.0 * p, np.full(n, 34.0)

    frame = np.arange(n, dtype=int)
    common = {
        "period": np.ones(n, dtype=int),
        "frame": frame,
        "time_s": time_s,
        "timestamp": [f"00:00:{value:04.1f}" for value in time_s],
        "ball_x": ball_x,
        "ball_y": ball_y,
        "ball_state": np.full(n, "detected", dtype=object),
        "ball_is_detected": np.ones(n, dtype=bool),
        "possession_team": possession_team,
        "possessing_player_id": possessing_player,
    }
    home = pd.DataFrame(
        {
            **common,
            "P10_x": attacker_x,
            "P10_y": attacker_y,
            "P8_x": ball_x,
            "P8_y": ball_y,
            "P1_x": np.full(n, 12.0),
            "P1_y": np.full(n, 34.0),
        }
    )
    away = pd.DataFrame(
        {
            **common,
            "D1_x": d1x,
            "D1_y": d1y,
            "D2_x": d2x,
            "D2_y": d2y,
            "D3_x": d3x,
            "D3_y": d3y,
        }
    )
    match = TrackingMatch(
        home=home,
        away=away,
        home_players=("P10", "P8", "P1"),
        away_players=("D1", "D2", "D3"),
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        attacking_team="home",
        flipped_periods=(),
    )
    return analyse_player(match, "home", "P10")


def _metrics(kind: str, result: AnalysisResult) -> dict[str, object]:
    eligible = result.frames.loc[result.frames["included"]]
    evaluated = not eligible.empty
    return {
        "scenario": kind,
        "label": SCENARIO_LABELS[kind],
        "evaluated": evaluated,
        "eligible_frames": int(len(eligible)),
        "raw_gravity_mean": float(eligible["raw_gravity"].mean()) if evaluated else np.nan,
        "raw_gravity_peak": float(eligible["raw_gravity"].max()) if evaluated else np.nan,
        "expected_gravity_mean": (
            float(eligible["expected_gravity"].mean()) if evaluated else np.nan
        ),
        "gravity_above_expectation_mean": (
            float(eligible["gravity_above_expectation"].mean())
            if evaluated
            else np.nan
        ),
        "maximum_committed_defenders": (
            int(eligible["committed_defenders"].max()) if evaluated else 0
        ),
        "maximum_normalized_displacement": (
            float(eligible["mean_normalized_displacement"].max())
            if evaluated
            else np.nan
        ),
        "eligibility_reason": (
            "eligible_gravity_frame"
            if evaluated
            else str(
                result.frames.loc[
                    result.frames["valid_frame"], "attacking_phase_exclusion_reason"
                ].mode().iloc[0]
            )
        ),
    }


@lru_cache(maxsize=1)
def run_synthetic_validation() -> ValidationRun:
    """Run all scenarios and evaluate explicit model-behaviour assertions."""

    results = {kind: build_scenario(kind) for kind in SCENARIO_LABELS}
    table = pd.DataFrame([_metrics(kind, result) for kind, result in results.items()])
    indexed = table.set_index("scenario")
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append((name, bool(passed), detail))

    for kind, result in results.items():
        eligible = result.frames.loc[result.frames["included"]]
        if eligible.empty:
            check(
                f"{kind}: excluded scores are N/A",
                result.frames.loc[~result.frames["included"], ["raw_gravity", "expected_gravity"]]
                .isna()
                .all()
                .all(),
                "Excluded frames must not be converted to zero or negative scores.",
            )
        else:
            finite = eligible[
                ["raw_gravity", "expected_gravity", "gravity_above_expectation"]
            ].to_numpy(dtype=float)
            check(
                f"{kind}: finite eligible outputs",
                bool(np.isfinite(finite).all()),
                "All evaluated outputs must be finite.",
            )
            check(
                f"{kind}: non-negative physical scores",
                bool(
                    eligible["raw_gravity"].ge(0).all()
                    and eligible["expected_gravity"].ge(0).all()
                ),
                "Raw and Expected Gravity must remain non-negative.",
            )

    check(
        "Defending frames are not evaluated",
        not bool(indexed.loc["non_attacking", "evaluated"]),
        "The selected player's team is out of possession.",
    )
    check(
        "Harmless goalkeeper-side possession is not evaluated",
        not bool(indexed.loc["harmless_deep", "evaluated"]),
        "Deep, static possession is not an attacking state.",
    )
    check(
        "No reaction is approximately zero",
        indexed.loc["no_reaction", "raw_gravity_peak"] < 0.01,
        "Distant stationary defenders should create negligible Raw Gravity.",
    )
    check(
        "One closer is positive",
        indexed.loc["single_close", "raw_gravity_peak"] > 0.05,
        "A closing defender should create positive Raw Gravity.",
    )
    check(
        "Multiple collapse exceeds a single closer",
        indexed.loc["multi_collapse", "raw_gravity_peak"]
        > indexed.loc["single_close", "raw_gravity_peak"],
        "Multiple player-directed reactions should score more strongly.",
    )
    check(
        "Movement to the ball is discounted",
        indexed.loc["toward_ball", "raw_gravity_peak"]
        < indexed.loc["single_close", "raw_gravity_peak"],
        "A defender moving primarily to the ball should score lower.",
    )
    check(
        "Individual structural departure exceeds block shift",
        indexed.loc["leaves_structure", "raw_gravity_peak"]
        > indexed.loc["block_shift", "raw_gravity_peak"],
        "Block-relative displacement should distinguish a marker from a team shift.",
    )
    check(
        "Far-side pin remains eligible",
        bool(indexed.loc["far_side_pin", "evaluated"]),
        "Ball distance alone must not exclude a winger pinning a defender.",
    )
    check(
        "Irrelevant off-ball player is excluded",
        not bool(indexed.loc["irrelevant_player", "evaluated"]),
        "A player outside both the ball zone and attacking structure is not evaluated.",
    )
    check(
        "Crowded box has non-negative context baseline",
        indexed.loc["crowded_box", "expected_gravity_mean"] > 0,
        "Naturally dangerous and dense contexts should raise Expected Gravity.",
    )
    check(
        "Exceptional box reaction exceeds ordinary crowding",
        indexed.loc["exceptional_box", "gravity_above_expectation_mean"]
        > indexed.loc["crowded_box", "gravity_above_expectation_mean"],
        "Unusual closing and rotation should separate from static box density.",
    )
    assertions = pd.DataFrame(checks, columns=["assertion", "passed", "detail"])
    return ValidationRun(results=results, table=table, assertions=assertions)


def write_synthetic_report(run: ValidationRun, output_dir: str | Path) -> None:
    """Write CSV audit tables and a readable pass/fail report."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    run.table.to_csv(destination / "synthetic_scenario_metrics.csv", index=False)
    run.assertions.to_csv(destination / "synthetic_assertions.csv", index=False)
    display_columns = [
        "label",
        "evaluated",
        "eligible_frames",
        "raw_gravity_mean",
        "raw_gravity_peak",
        "expected_gravity_mean",
        "gravity_above_expectation_mean",
        "maximum_committed_defenders",
    ]
    header = "| " + " | ".join(display_columns) + " |"
    divider = "| " + " | ".join(["---"] * len(display_columns)) + " |"
    metric_rows = [header, divider]
    for row in run.table[display_columns].itertuples(index=False, name=None):
        values = []
        for value in row:
            values.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        metric_rows.append("| " + " | ".join(values) + " |")
    lines = [
        "# Football Gravity synthetic validation",
        "",
        f"Overall result: **{'PASS' if run.passed else 'FAIL'}**",
        "",
        "The suite evaluates attacking eligibility separately from physical Raw Gravity. "
        "Excluded frames remain not applicable rather than becoming zero-valued observations.",
        "",
        "## Scenario metrics",
        "",
        *metric_rows,
        "",
        "## Assertions",
        "",
    ]
    for row in run.assertions.itertuples():
        lines.append(
            f"- {'PASS' if row.passed else 'FAIL'} — {row.assertion}: {row.detail}"
        )
    failures = run.assertions.loc[~run.assertions["passed"]]
    lines.extend(["", "## Failures", ""])
    if failures.empty:
        lines.append("None.")
    else:
        for row in failures.itertuples():
            lines.append(f"- {row.assertion}: {row.detail}")
    (destination / "synthetic_validation_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
