# Football Gravity: defensible resume and interview claims

This guide separates what the repository demonstrates from what remains
experimental. The wording is intentionally evidence-first.

## Safe claims

- Conceived and implemented an interpretable metric for defensive attention in
  football tracking data.
- Engineered defender-to-attacker relative-position vectors, dot-product
  closing velocity, exponential spatial decay, player-versus-ball directional
  comparison, and defensive-block-relative displacement.
- Built provider-independent ingestion for 10 Hz tracking data, including
  coordinate normalization and confidence weighting for extrapolated positions.
- Processed 10 professional matches, producing 149 qualifying player-match
  performances across 108 unique players.
- Separated on-ball and relevant off-ball attacking states from non-applicable
  frames, then aggregated adjacent frames into interpretable involvements.
- Performed synthetic, behavioural, visual, parameter-sensitivity, leakage, and
  leave-one-match-out robustness testing.
- Built a leakage-controlled forward-outcome diagnostic with clustered
  uncertainty and Benjamini–Hochberg false-discovery-rate correction.
- Reported unfavorable and specification-sensitive findings: higher Gravity was
  associated with lower immediate attacking outcomes in this sample.
- Completed a separate observational teammate-space diagnostic. Independent
  geometric outcomes showed provisional associations, the local 5 m density
  effect was small, and passing-lane openness did not support the hypothesis.
- Maintained an auditable distinction among non-negative Raw Gravity, Expected
  Gravity, and signed Gravity Above Expectation.

## Claims requiring qualification

- Rankings and score bands are sample-relative to 10 SkillCorner Open Data
  matches, not universal player ratings.
- Raw Gravity represents modelled defensive pull from observed movement; it is
  not a complete measure of player quality or attacking value.
- The immediate forward-outcome associations were negative within this sample
  and are in-sample associations, not out-of-sample forecasts.
- Expected Gravity is systematically high in the current sample and remains
  miscalibrated.
- The teammate-space result is a provisional association with geometry. The
  binary criterion and defender-reallocation proxy partly reuse Gravity
  contributor identification; independent nearest-defender and density
  outcomes have greater evidential value. It does not prove causality or useful
  space.
- The sample contains only 10 matches from one competition and one tracking
  provider.

## Unsupported claims

- Gravity predicts improved attacking outcomes.
- Gravity proves player value or identifies universally undervalued players.
- The model establishes causality or directly observes defender intent.
- The model is ready for production scouting or commercial decision-making.
- Rankings are comparable across leagues, seasons, or tracking providers.
- Teammate space creation or usable passing-lane creation has been proven.

## Recommended three-bullet resume version

- Developed an interpretable spatiotemporal model of defensive attention using
  defender-to-attacker vectors, dot-product closing-velocity projections,
  exponential spatial decay, ball-relative movement, and defensive-block
  displacement.
- Built a provider-independent Python pipeline processing 10 Hz tracking data
  across 10 professional matches, 149 qualifying player performances, and 108
  players; validated the signal through 66 automated tests, visual audits,
  sensitivity analysis, clustered statistical models, FDR correction, and
  leave-one-match-out robustness.
- Designed follow-on experiments evaluating immediate attacking outcomes and
  teammate-space reallocation, identifying model limitations and provisional
  relationships without modifying the core signal to improve results.

## Recommended two-bullet resume version

- Developed Football Gravity, an interpretable Python model measuring
  defensive attention from 10 Hz professional tracking data using vector
  projections, spatial decay, ball-relative movement, and defensive-block
  context.
- Analysed 10 matches, 149 qualifying player performances, and 108 players;
  built a 66-test validation stack spanning synthetic tactics, visual audits,
  parameter sensitivity, leakage controls, FDR-adjusted models, and
  leave-one-match-out robustness.

## 30-second interview explanation

Football statistics usually record what an attacker does with the ball, but not
the defensive resources the player consumes. I built Football Gravity to turn
that qualitative idea into an interpretable tracking-data signal. It measures
how defenders close, enter distance zones, move toward the player rather than
the ball, and leave their team block, while excluding irrelevant defensive
phases and discounting uncertain positions. I tested it on 10 professional
matches with synthetic scenarios, visual audits, sensitivity tests, and two
statistical diagnostics. The first found evidence against improved immediate
outcomes; the second found a provisional association with teammate-space
geometry and a defender-reallocation proxy. The value of the project is
the transparent signal construction and honest model-risk process, not a claim
of causal or production-ready player valuation.

## One-sentence LinkedIn or project description

Football Gravity is an empirically evaluated Python research prototype that
uses professional tracking data, interpretable geometry, and rigorous robustness
checks to measure movement consistent with defensive attention—while clearly
separating that signal from unproven claims about player value or causality.
