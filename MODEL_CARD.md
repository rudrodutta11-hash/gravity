# Football Gravity model card

## Model summary

Football Gravity is an interpretable tracking-data model that estimates the physical defensive attention attracted by an attacking player. It combines proximity, movement, player-versus-ball direction, block-relative displacement, attacking eligibility, and position-data confidence.

The primary output, Raw Gravity, is non-negative. Expected Gravity is a contextual baseline. Gravity Above Expectation is a signed diagnostic and is not the primary rating.

## Intended use

- exploratory football analytics;
- analysis of defender movement around attacking players;
- sequence review and tactical research;
- prototyping interpretable spatial metrics;
- demonstrating a reproducible analytics workflow.

## Non-intended use

- automated recruitment or transfer decisions;
- universal or cross-league player ratings;
- causal claims about defender intent;
- evaluating players from event data alone;
- analysing matches without legally available tracking data;
- gambling, medical, disciplinary, or contractual decisions;
- claiming that a high score proves player quality.

## Data source

Development and validation used 10 public 2024/25 Australian A-League matches from [SkillCorner Open Data](https://github.com/SkillCorner/opendata). The data is broadcast-derived tracking at 10 Hz and includes detected and extrapolated positions.

Raw data is not distributed with this repository. See `THIRD_PARTY_NOTICES.md` for attribution.

## Model assumptions

- Tracking coordinates are sufficiently accurate after smoothing and physical plausibility filters.
- Defender movement toward a player, relative to movement toward the ball and team block, is informative about defensive attention.
- The selected team's attacking direction can be standardized by period.
- Eligible attacking frames can be distinguished from defending and harmless possession.
- A trailing defensive centroid is a useful, imperfect reference for structural displacement.
- Confidence weighting partially reflects the lower reliability of extrapolated positions.
- Involvement windows are more meaningful units than isolated 0.1-second frames.

## Outputs

- **Raw Gravity:** non-negative physical defensive pull.
- **Expected Gravity:** non-negative ordinary contextual pressure.
- **Gravity Above Expectation:** Raw minus Expected; may be negative.
- on-ball and relevant off-ball Gravity;
- defender-level distance, closing, direction, displacement and confidence;
- involvement-level means, peaks and area under the curve;
- eligibility and exclusion reasons.

## Validation performed

- 66 passing software tests, including 18 predictive-specific and 9 teammate-space-specific checks;
- 12 synthetic tactical scenarios with 32 behavioural assertions;
- one complete-match, six-player visual audit;
- 150 selected high/medium/low/excluded pitch images and six short sequences;
- all 10 SkillCorner matches analysed;
- 149 qualifying player-match performances and 108 unique players;
- top/middle/bottom extreme review;
- seven small parameter perturbations across six rank-stratified players.

The leakage-controlled forward-outcome diagnostic used 11,867 analyzable
involvements and 2,238 possession clusters. Its three preregistered primary
controlled associations were statistically significant after FDR correction
and negative. This is evidence against presenting Gravity as a standalone
positive attacking-outcome metric in this sample; it is not evidence of
causality or out-of-sample prediction.

The experiment classification is
`evidence_against_positive_outcome_hypothesis`: the consistently negative
associations are evidence against improved immediate outcomes, not evidence
that Gravity causes worse outcomes.

A separate observational teammate-space diagnostic used 16,228 involvement windows, 2,628
possession clusters, and 160,980 teammate observations. Higher Gravity was
provisionally associated with teammate-space geometry: greater maximum
teammate separation, a statistically detectable but small reduction in local
5 m defensive density, and a defender-reallocation proxy after contextual
controls. Passing-lane openness was null in the
controlled model and negative in matched comparisons. The study is
observational and does not prove that a selected player caused the space.

The tested parameter variants produced rank correlations from `0.886` to `1.000` and mean top-frame Jaccard overlap from `0.877` to `1.000`.

## Known biases and failure modes

### Natural crowding

Raw Gravity remains correlated with local defensive density (`r = 0.555`). Crowded goalmouths and set plays can score too highly. A reviewed set-play example produced Raw Gravity `3.677` with eight committed defenders.

### Expected Gravity calibration

The rule-based Expected Gravity baseline is systematically high in the current sample. All 149 qualifying player-match performances had negative average Gravity Above Expectation. This diagnostic should be treated as experimental until a held-out learned baseline is validated.

### Stationary off-ball influence

The movement-heavy formulation may understate a winger who pins a defender without producing visible closing movement.

### Context and position

Distance to goal and naturally crowded playing positions still influence Raw Gravity. Set plays are enriched among the highest-scoring frames.

### Downstream-outcome interpretation

Higher Gravity was associated with lower immediate ball progression,
pitch-value-proxy change, and teammate reception in space in the available
sample. Congestion or successful defensive constraint may explain this
pattern. Gravity should not be described as predicting improved attacking
outcomes.

### Teammate-space attribution

The first teammate-space experiment received a `provisional_support`
classification, but two outcomes—the attributed binary criterion and
defender-reallocation proxy—partly reuse Gravity contributor identification.
The independent nearest-defender and density outcomes have greater evidential
value; the density effect is statistically detectable but small in magnitude;
passing-lane openness did not support the hypothesis. Matched comparisons do
not identify causality.

### Sample and provider dependence

Published percentiles describe only the available 10-match SkillCorner population. Scores are not calibrated across competitions, seasons, providers, or tracking frequencies.

## Broadcast-derived tracking limitations

- Some players are off-screen and extrapolated.
- SkillCorner reports approximately 97% player-identity accuracy in the open dataset.
- Ball position and possession labels are not available on every frame.
- Velocity and acceleration are inferred from sampled coordinates.
- Short-lived errors can survive smoothing.
- The model cannot observe communication, tactical instruction, body orientation, or defender intent directly.

Detected positions receive weight `1.0`; extrapolated positions receive `0.65` by default. Results retain confidence indicators rather than treating every coordinate equally.

## Interpretation warning

Football Gravity measures movement consistent with defensive attention. It does not prove why a defender moved, whether the selected player caused the movement, or whether the attack produced value.

Do not interpret a provisional percentile as a universal ability score. Manual sequence review remains part of the validation process.

## Current readiness

The model is an empirically evaluated and visually audited research prototype
suitable for broader research testing and portfolio demonstration. It is not
ready for production scouting, universal ratings, causal interpretation, or
claims of improved attacking-outcome prediction.

See [`results/predictive_value/`](results/predictive_value/README.md) and
[`results/space_creation/`](results/space_creation/README.md) for lightweight
public evidence summaries.
