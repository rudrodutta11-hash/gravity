# Football Gravity: defensible resume and interview claims

This guide presents the repository's demonstrated capabilities and its active
development roadmap in interview-ready language.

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
- Used a leakage-controlled downstream study to establish a clear distinction
  between defensive attention and the attack's subsequent conversion of that
  attention into value.
- Completed a separate observational teammate-space diagnostic. Independent
  geometric outcomes showed provisional associations with teammate separation,
  local defensive density, and defender reallocation; the planned validation
  phase adds independent space-quality targets, expert labels, and held-out
  matches.
- Maintained an auditable distinction among non-negative Raw Gravity, Expected
  Gravity, and signed Gravity Above Expectation.

## Claims requiring qualification

- Rankings and score bands are sample-relative to 10 SkillCorner Open Data
  matches, not universal player ratings.
- Raw Gravity represents modelled defensive pull from observed movement; it is
  not a complete measure of player quality or attacking value.
- Gravity currently measures defensive attention, not downstream attacking
  conversion; a separate Gravity Exploitation layer is a defined next step.
- Expected Gravity is an experimental secondary baseline undergoing held-out,
  role- and context-aware calibration.
- The teammate-space result is a provisional association with geometry;
  independent space-quality measurement and expert-labelled attribution remain
  active development areas.
- The sample contains only 10 matches from one competition and one tracking
  provider.

**Resolution plan:** expand to held-out matches and a second provider, calibrate
Expected Gravity by role and tactical phase, add expert-labelled involvements,
and publish uncertainty-aware score bands. Downstream attacking conversion will
be evaluated as a separate Gravity Exploitation layer rather than folded into
Raw Gravity.

## Claims reserved for future validation

- Gravity predicts improved attacking outcomes.
- Gravity proves player value or identifies universally undervalued players.
- The model establishes causality or directly observes defender intent.
- The model is ready for production scouting or commercial decision-making.
- Rankings are comparable across leagues, seasons, or tracking providers.
- Teammate space creation or usable passing-lane creation has been proven.

**Validation path:** freeze the current signal before acquiring new data, test
it once on an unseen multi-competition sample, compare it with independent
expert labels and existing scouting measures, and run a prospective analyst
pilot before making any production or cross-league claim.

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
  teammate-space reallocation, establishing the distinction between attention
  attracted and attention converted while preserving the original core signal.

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
statistical diagnostics. The downstream study clarified that defensive burden
and attacking conversion should be measured separately; the teammate-space
study found provisional associations with teammate geometry and defender
reallocation. The result is an interpretable, auditable prototype with a clear
path toward contextual calibration and broader validation.

## One-sentence LinkedIn or project description

Football Gravity is an empirically evaluated Python research prototype that
uses professional tracking data, interpretable geometry, and rigorous robustness
checks to measure movement consistent with defensive attention and separate
attention attracted from the attack's subsequent conversion of that attention.
