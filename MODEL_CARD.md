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

**Development pathway:** any expansion into scouting decision support will use
human-in-the-loop review, role-specific held-out calibration, multi-provider
replication, uncertainty intervals, and prospective testing against existing
workflows. Raw Gravity will remain an interpretable input rather than an
automated decision rule.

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

**Assumption-testing plan:** compare the centroid baseline with defensive-line
and assignment-based references, repeat headline metrics on detected-only and
confidence-stratified samples, and use blinded sequence review to test whether
eligibility and involvement boundaries match tactical judgment.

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

The leakage-controlled downstream diagnostic used 11,867 analyzable
involvements and 2,238 possession clusters. It established an important
interpretation boundary: Gravity captures defensive burden and resource
concentration, while subsequent attacking conversion should be evaluated as a
separate analytical layer. Full coefficient-level findings are retained in the
linked technical report.

A separate observational teammate-space diagnostic used 16,228 involvement windows, 2,628
possession clusters, and 160,980 teammate observations. Higher Gravity was
provisionally associated with teammate-space geometry: greater maximum
teammate separation, reduced local 5 m defensive density, and a
defender-reallocation proxy after contextual controls. Independent space-quality
measurement and attribution remain active development areas.

The tested parameter variants produced rank correlations from `0.886` to `1.000` and mean top-frame Jaccard overlap from `0.877` to `1.000`.

## Current model-development scope

### Natural crowding

Local defensive density is an important contextual driver of Raw Gravity. The
next calibration stage adds phase-, density-, and set-piece-specific reporting
while preserving the physical attention recorded in crowded states.

### Expected Gravity calibration

Expected Gravity is an optional experimental baseline and is not used as the
headline player rating. A held-out, role- and context-aware calibration is under
development; Raw Gravity remains the primary validated output.

### Stationary off-ball influence

Persistent assignment, stationary marking, and far-side pinning features are
being expanded to complement the current movement-based signal.

### Context and position

Role-, location-, phase-, and set-piece-specific score bands are part of the
next normalization stage.

### Downstream-outcome interpretation

The downstream study supports treating Gravity as defensive burden rather than
as a standalone attacking-value score. A separate Gravity Exploitation layer
is under development to measure how effectively attention is converted into
subsequent value.

### Teammate-space attribution

The first teammate-space experiment received a `provisional_support`
classification. Development now focuses on fully independent space-quality
targets, stronger attribution, and expert-labelled tactical sequences.

### Sample and provider dependence

Published percentiles currently describe the 10-match SkillCorner comparison
population. Cross-competition and cross-provider calibration is a planned
extension.

## Broadcast-derived tracking scope

- Some players are off-screen and extrapolated.
- SkillCorner reports approximately 97% player-identity accuracy in the open dataset.
- Ball position and possession labels are not available on every frame.
- Velocity and acceleration are inferred from sampled coordinates.
- Short-lived errors can survive smoothing.
- The model cannot observe communication, tactical instruction, body orientation, or defender intent directly.

Detected positions receive weight `1.0`; extrapolated positions receive `0.65` by default. Results retain confidence indicators rather than treating every coordinate equally.

**Planned data validation:** repeat results across extrapolation weights and a
detected-only subset, add synchronized video or body-orientation features where
licensing permits, and ask independent football reviewers to label defender
responsibility and player-directed reactions without seeing the model score.

## Interpretation warning

Football Gravity measures movement consistent with defensive attention. It does not prove why a defender moved, whether the selected player caused the movement, or whether the attack produced value.

**Planned attribution test:** build a blinded expert-labelled sequence set,
compare player-directed versus ball-directed judgments with defender-level
model contributions, and validate the frozen specification on unseen matches.

Do not interpret a provisional percentile as a universal ability score. Manual sequence review remains part of the validation process.

**Planned score calibration:** publish role-specific percentiles with bootstrap
uncertainty only after expanding to additional competitions and providers, then
measure season-to-season and provider-to-provider stability before presenting a
broader rating.

## Current readiness

The model is an empirically evaluated and visually audited tracking-analytics
prototype suitable for tactical research, portfolio demonstration, and product
discovery. The next stage is expert-labelled validation, held-out contextual
calibration, and expansion beyond the initial comparison population.

See [`results/predictive_value/`](results/predictive_value/README.md) and
[`results/space_creation/`](results/space_creation/README.md) for lightweight
public evidence summaries.
