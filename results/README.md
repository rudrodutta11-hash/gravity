# Published validation results

This directory contains lightweight aggregate evidence from the completed validation run. It intentionally excludes raw tracking data, frame-level player coordinates, and bulky generated audit trees.

## Scope

- 10 professional A-League matches analysed;
- 193 total-minute candidates inspected;
- 149 qualifying player-match performances;
- 108 unique players after recurring IDs were aggregated;
- 12 synthetic tactical scenarios;
- 32 passing behavioural assertions;
- 39 passing repository tests;
- seven parameter-sensitivity variants;
- complete visual review of high-, medium-, low- and excluded moments for six players in match `2015213`.

## Files

- `player_ranking.csv`: provisional unique-player ranking.
- `player_match_performances.csv`: qualifying player-match audit table.
- `provisional_score_bands.csv`: sample-relative empirical boundaries.
- `complete_match_six_player_metrics.csv`: formal complete-match comparison.
- `parameter_sensitivity_summary.csv`: rank and timestamp stability.
- `synthetic_assertions.csv`: behavioural test results.
- `failure_mode_checks.json`: crowding, location, confidence and duration diagnostics.
- `match_quality_comparison.csv`: cross-match coverage scan.

The rankings are provisional within this specific SkillCorner sample. They are not universal ratings and should not be compared across leagues or tracking providers without recalibration.

