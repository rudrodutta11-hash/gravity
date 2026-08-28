# Teammate-space geometry and defender-reallocation-proxy diagnostic

This folder contains lightweight aggregate results from a separate study of
whether higher player-specific Gravity is associated with defenders leaving
prior responsibilities and with measurable changes in teammate space.

## Sample

- 10 SkillCorner Open Data matches;
- 149 qualifying player-match performances and 108 players;
- 16,228 involvement windows with before/after geometry;
- 16,098 complete primary-model rows;
- 2,628 possession clusters;
- 160,980 teammate-involvement observations;
- 15,099 open-play and 1,129 set-play involvements.

## Result

Higher Gravity had a provisional association with teammate-space geometry:
greater maximum teammate nearest-defender distance, a statistically detectable
but small reduction in average 5 m defensive density, and a
defender-reallocation proxy after contextual controls. The positive signs
remained in open play and all ten leave-one-match-out refits.

**Planned strengthening:** repeat the geometry study on held-out matches,
publish role- and phase-specific estimates with uncertainty, and add expert
labels for whether the measured space was tactically usable.

Passing-lane openness did not support the hypothesis: its controlled estimate
was null, and its matched high-minus-low estimate was negative.

**Planned lane refinement:** replace the single geometric proxy with a
directional lane model that incorporates intended receiver, ball trajectory,
defender interception time, run timing, and body orientation where available.
The revised measure will be checked against blinded video or sequence labels
before being used as a product claim.

The attributed binary criterion and defender-reallocation proxy partly reuse
the defender-contributor identification used by Gravity. The independent
nearest-defender and density outcomes therefore have greater evidential value.
Matching is observational and does not identify causality.

**Planned attribution test:** define space outcomes independently of Gravity's
contributor rules, have reviewers label prior defender responsibility without
seeing the score, and validate the frozen attribution model on unseen
possessions.

**Evidence classification: `provisional_support`.** This is not proof that the
selected player caused the observed geometry, that any space had value, or that
the metric generalizes beyond the sample.

**Resolution milestone:** require the positive direction to persist in open
play, across roles, across providers, and under expert-labelled validation
before upgrading the evidence classification.

## Files

- [`primary_results.csv`](primary_results.csv): five preregistered controlled,
  open-play, matched, FDR-adjusted, and leave-one-match-out summaries.
- [`matched_context_summary.csv`](matched_context_summary.csv): high-minus-low
  comparisons within similar tactical contexts.
- [`test_and_integrity_summary.md`](test_and_integrity_summary.md): attribution,
  overlap, contextual stress-test, and test coverage.

The implementation is in
[`src/space_creation_validation.py`](../../src/space_creation_validation.py).
Large teammate-level tables, defender-link rows, caches, and the 85-image local
audit tree remain git-ignored.
