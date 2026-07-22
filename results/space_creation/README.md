# Teammate-space and defender-reallocation diagnostic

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

Higher Gravity was provisionally associated with greater maximum teammate
nearest-defender distance, a small reduction in average 5 m defensive density,
and attributed defender reallocation after contextual controls. The positive
signs remained in open play and all ten leave-one-match-out refits.

Passing-lane openness did not support the hypothesis: its controlled estimate
was null, and its matched high-minus-low estimate was negative.

The attributed binary criterion and defender-reallocation score partly reuse
the defender-contributor identification used by Gravity. Independent geometric
outcomes therefore carry more validation weight. Matching is observational and
does not identify causality.

**Evidence classification: `provisional_support`.** This is not proof that the
selected player caused the observed space, that the space had value, or that
the metric generalizes beyond the sample.

## Files

- [`primary_results.csv`](primary_results.csv): five preregistered controlled,
  open-play, matched, FDR-adjusted, and leave-one-match-out summaries.
- [`matched_context_summary.csv`](matched_context_summary.csv): high-minus-low
  comparisons within similar tactical contexts.
- [`test_and_integrity_summary.md`](test_and_integrity_summary.md): attribution,
  overlap, failure-mode, and test coverage.

The implementation is in
[`src/space_creation_validation.py`](../../src/space_creation_validation.py).
Large teammate-level tables, defender-link rows, caches, and the 85-image local
audit tree remain git-ignored.
