# Published validation results

This directory contains lightweight aggregate evidence from the completed validation run. It intentionally excludes raw tracking data, frame-level player coordinates, and bulky generated audit trees.

## Scope

- 10 professional A-League matches analysed;
- 193 total-minute candidates inspected;
- 149 qualifying player-match performances;
- 108 unique players after recurring IDs were aggregated;
- 12 synthetic tactical scenarios;
- 32 passing behavioural assertions;
- 66 passing repository tests: 18 predictive-specific, 9 teammate-space-specific, and 39 other model, adapter, reporting, and validation checks;
- seven parameter-sensitivity variants;
- complete visual review of high-, medium-, low- and excluded moments for six players in match `2015213`.

## Files

- `player_ranking.csv`: provisional unique-player ranking.
- `player_match_performances.csv`: qualifying player-match audit table.
- `provisional_score_bands.csv`: sample-relative empirical boundaries.
- `complete_match_six_player_metrics.csv`: formal complete-match comparison.
- `parameter_sensitivity_summary.csv`: rank and timestamp stability.
- `synthetic_assertions.csv`: behavioural test results.
- `failure_mode_checks.json`: contextual stress tests covering crowding, location, confidence and duration.
- `match_quality_comparison.csv`: cross-match coverage scan.
- [`predictive_value/`](predictive_value/README.md): leakage-controlled forward-outcome diagnostic, aggregate coefficients, uncertainty, FDR correction, and leave-one-match-out summaries.
- [`space_creation/`](space_creation/README.md): separate observational teammate-space geometry and defender-reallocation-proxy diagnostic with aggregate controlled, open-play, matched-context, and robustness summaries.

The rankings are provisional within this specific SkillCorner sample. They are not universal ratings and should not be compared across leagues or tracking providers without recalibration.

**Planned calibration:** freeze the current scoring specification, expand to
held-out matches from additional competitions and providers, create role- and
phase-specific comparison groups, and attach bootstrap uncertainty and sample
warnings before publishing broader percentiles.

Only lightweight aggregate results are published. Raw tracking, provider-derived row-level tables, and the full local visual-audit tree remain excluded.
