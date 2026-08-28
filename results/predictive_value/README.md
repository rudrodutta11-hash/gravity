# Forward-outcome diagnostic

This folder contains lightweight aggregate results from the completed,
leakage-controlled Football Gravity forward-outcome experiment. The full
47,439-row outcome table remains git-ignored because it is bulky and contains
unnecessary provider-derived row-level information.

## Research question

After a Gravity involvement ends, is higher mean Raw Gravity associated with
improved attacking outcomes over the next 5–10 seconds?

## Sample

- 16,238 qualifying involvement inputs;
- 11,867 involvements with at least one future possession frame;
- 47,439 long-form outcome windows;
- 2,238 possession clusters;
- 10 matches and 108 player IDs;
- 4,371 exclusions with no future possession frames.

## Result

All three preregistered primary controlled associations were statistically
significant after Benjamini–Hochberg correction and negative. Open-play
coefficients were also negative, and all 30 leave-one-match-out refits retained
the negative sign.

**Planned product response:** keep Raw Gravity unchanged as a measure of
defensive burden and develop a separate Gravity Exploitation layer for what
happens next. That layer will model outcome conversion conditional on location,
role, phase, pressure, and possession state instead of requiring defensive
attention itself to predict a positive outcome.

This does not show that Gravity causes worse outcomes. It suggests that Gravity
may peak in difficult or congested situations where defenders successfully
constrain the attack. The experiment does not establish causality or
out-of-sample prediction and does not support claiming that Gravity predicts
improved attacking outcomes.

**Planned validation:** freeze both specifications before acquiring new data,
repeat the study on unseen matches from another competition or provider, use
predeclared outcome windows, and add blinded expert review of high-Gravity
sequences to distinguish successful defensive constraint from missed attacking
opportunity.

**Experiment classification:
`evidence_against_positive_outcome_hypothesis`.** This label reflects the
significant, consistently negative primary associations; it does not mean that
Gravity causes worse outcomes.

**Resolution milestone:** report Defensive Gravity and Gravity Exploitation as
two separate axes, then promote the exploitation layer only if its direction,
calibration, and decision value hold in a genuinely held-out sample.

## Files

- [`predictive_value_report.md`](predictive_value_report.md): method, results,
  interpretation, limitations, and mitigation roadmap.
- [`primary_results.csv`](primary_results.csv): the three FDR-controlled primary
  estimates and robustness fields.
- [`model_coefficients_summary.csv`](model_coefficients_summary.csv): controlled
  and open-play model rows.
- [`quartile_descriptives_summary.csv`](quartile_descriptives_summary.csv):
  bottom/middle/top descriptive comparisons.
- [`leave_one_match_out_summary.csv`](leave_one_match_out_summary.csv): sign and
  coefficient stability after omitting each match.
- [`test_and_integrity_summary.md`](test_and_integrity_summary.md): leakage,
  sample-integrity, and test coverage.

The implementation is in
[`src/predictive_value.py`](../../src/predictive_value.py).
