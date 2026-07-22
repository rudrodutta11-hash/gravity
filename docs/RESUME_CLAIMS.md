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
- Completed a separate observational teammate-space and defender-reallocation
  diagnostic. Several geometric outcomes showed provisional positive
  associations, while passing-lane openness did not.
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
- The teammate-space result is provisional, observational, and partly dependent
  on how defender contribution is attributed. It does not prove causality or
  that the resulting space was useful.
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

- Built an interpretable Python model that converts 10 Hz professional football
  tracking data into frame- and involvement-level measures of defensive
  attention using spatial decay, relative motion, and defensive-block context.
- Analysed 10 matches, 149 qualifying player-match performances, and 108 players;
  created provider-independent ingestion, confidence controls, and 66 automated
  tests spanning synthetic tactics, leakage boundaries, and robustness checks.
- Designed leakage-controlled forward-outcome and teammate-space diagnostics
  with clustered models, FDR correction, matched contexts, and leave-one-match-out
  analysis; documented both negative and provisional findings without tuning the
  core signal.

## Recommended two-bullet resume version

- Developed Football Gravity, an interpretable spatiotemporal model of defensive
  attention from 10 Hz tracking data, covering 10 professional matches, 149
  qualifying player-match performances, and 108 players.
- Built an auditable validation stack with 66 tests, visual and sensitivity
  review, leakage controls, FDR correction, matched-context comparisons, and
  leave-one-match-out robustness; openly reported unfavorable results.

## 30-second interview explanation

Football statistics usually record what an attacker does with the ball, but not
the defensive resources the player consumes. I built Football Gravity to turn
that qualitative idea into an interpretable tracking-data signal. It measures
how defenders close, enter distance zones, move toward the player rather than
the ball, and leave their team block, while excluding irrelevant defensive
phases and discounting uncertain positions. I tested it on 10 professional
matches with synthetic scenarios, visual audits, sensitivity tests, and two
statistical diagnostics. The first found that high Gravity did not predict
better immediate outcomes; the second found provisional associations with some
forms of teammate space and defender reallocation. The value of the project is
the transparent signal construction and honest model-risk process, not a claim
of causal or production-ready player valuation.

## One-sentence LinkedIn or project description

Football Gravity is an empirically evaluated Python research prototype that
uses professional tracking data, interpretable geometry, and rigorous robustness
checks to measure movement consistent with defensive attention—while clearly
separating that signal from unproven claims about player value or causality.
