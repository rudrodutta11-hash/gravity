# Predictive diagnostic: test and integrity summary

## Boundary and leakage controls

Predictor construction ends at each involvement's `end_frame`. Tracking and
dynamic-event outcomes begin strictly on the following frame. Fixed horizons
are capped at possession loss, and no post-boundary coordinate or event enters
the Gravity predictor.

The predictive-specific suite contains 18 tests, including checks that:

- an event exactly on `end_frame` is excluded and the next frame is included;
- fixed windows stop at possession loss;
- no future coordinate enters Gravity construction;
- attacking-third and penalty-area entry require starting outside the zone;
- progression is oriented toward the opponent's goal;
- opponent events are excluded;
- the possession-end window does not define retention;
- set-piece removal changes only the open-play sample;
- known-positive and known-null synthetic effects are recovered appropriately;
- involvements in one possession share a cluster identifier;
- controlled synthetic reports recover positive, significant-negative, and
  non-detectable evidence states appropriately.

## Sample integrity

- Input involvements: 16,238.
- Analyzable involvements: 11,867.
- No-future-possession exclusions: 4,371.
- Outcome rows: 47,439.
- Possession clusters: 2,238.
- Primary controlled tests in the FDR family: 3.
- Leave-one-match-out primary refits: 30/30.

## Repository test status

The final local release audit records 66 passing repository tests: 18
predictive-specific, 9 teammate-space-specific, and 39 other model, adapter,
eligibility, geometry, and behavioural tests.
