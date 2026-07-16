# Football Gravity: Project Memo

## 1. Executive Summary

Football Gravity is a quantitative research prototype that attempts to measure defensive attention in football. The premise is that conventional outcome statistics record what happens to the ball but often miss what an attacker causes defenders to do. A player may create value by drawing a second defender, pulling a full-back away from the defensive line, or pinning an opponent far from the ball. Those reactions can create space and improve the options available to teammates even when the player does not receive a pass, take a shot, or register an assist.

The model converts player and ball tracking data into an interpretable, non-negative Raw Gravity signal. It separately estimates Expected Gravity for the same spatial context and reports Gravity Above Expectation as a signed diagnostic. Defensive or irrelevant frames are not scored. This prevents long periods in which the player’s team is defending from reducing an attacking-impact measure.

The current evidence covers 10 professional A-League matches, 149 qualifying player-match performances, and 108 unique players from SkillCorner Open Data. Validation includes 39 automated tests, 12 synthetic tactical scenarios, 32 behavioural assertions, manual sequence review, confidence controls, failure-mode analysis, and parameter sensitivity. The result is a validated research prototype rather than a finished scouting or commercial product.

## 2. Problem

Goals and assists are sparse, outcome-dependent measures. Expected goals and expected assists improve the description of chance quality, while dribble and progression statistics describe useful actions earlier in possession. All remain primarily ball-centric.

This creates an attribution gap. Consider an attacker who receives between the lines and causes two defenders to collapse before making a simple pass. The pass may receive little statistical credit, although the defensive reaction created the opening. Similarly, a winger can hold width and pin a full-back, preventing defensive help on the opposite side without touching the ball. A striker’s run can move a centre-back and open a receiving lane for a teammate, but event data may record only the teammate’s action.

Traditional measures are therefore incomplete when the economic object of interest is attacking influence rather than the final recorded outcome. Football Gravity focuses on the scarce resource being consumed: defensive positioning and attention.

## 3. Hypothesis

The central hypothesis is:

> **Tracking-derived defensive attraction contains incremental information about a player’s attacking influence.**

The hypothesis does not assume that every nearby defender is reacting to the selected player. It requires evidence in movement, direction, structural displacement, and attacking context. The signal is intended to complement—not replace—event statistics and tactical review.

## 4. Signal Construction

For every tracking frame, the model calculates a relative-position vector from each defender to the selected attacker. Dividing that vector by its length produces a unit direction vector. The defender’s velocity is projected onto this direction using a dot product. A positive projection is closing velocity toward the attacker; a negative projection indicates movement away.

Distance is converted into an exponential proximity score, so close defenders contribute more while distant defenders decay smoothly rather than disappearing at a single threshold. Configurable 3 m, 5 m, 8 m, and 12 m zones separately record defenders inside, entering, or leaving the attacker’s surrounding space.

Movement toward the attacker is compared with movement toward the ball. This matters because a defender closing the ball should not automatically be interpreted as reacting specifically to an off-ball player. The reaction heuristic also uses recent distance reduction, zone entry, possession, recent ball engagement, post-release following, and displacement from a normal defensive position.

Defensive displacement is evaluated relative to nearby teammates and the defensive-team centroid. This helps distinguish one defender abandoning the block from an ordinary whole-team shift. The centroid’s movement is retained as its own observable feature.

Eligibility is deliberately asymmetric. On-ball frames are evaluated only during meaningful attacking possession or transition. Off-ball frames can remain eligible when the player pins a defender, threatens a forward run, or occupies an advanced lane. Frames in which the team is defending, possession is uncertain, the ball is out of play, or the player has no plausible role in the attack are marked not applicable. They are not assigned zero or negative Gravity and are excluded from averages.

Finally, directly detected positions and extrapolated positions are not treated equally. Detected observations receive full reliability; extrapolated observations receive a configurable default weight of 0.65. Frame and sequence outputs preserve confidence scores, direct-detection percentages, missing-defender indicators, and low-confidence flags.

Raw Gravity is the non-negative, confidence-weighted sum of defender-level attention. Expected Gravity is a separate non-negative contextual baseline based on location, possession, local density, transition state, player speed, and block motion. Gravity Above Expectation equals Raw minus Expected and may be negative without implying negative physical attraction.

Adjacent qualifying frames are grouped into involvement windows. This prevents every tenth of a second from being treated as an independent event and permits comparison using involvement means, peaks, duration, and area under the curve.

## 5. Data

Phase 1 uses SkillCorner Open Data: broadcast-derived tracking sampled at 10 frames per second for 10 Australian A-League matches from the 2024/25 season. The source includes match and lineup metadata, player and ball coordinates, possession information, pitch dimensions, player identifiers, and whether each position was directly detected or extrapolated.

The multi-match analysis inspected 193 total-minute candidates. After configurable requirements for playing time, eligible attacking minutes, involvement count, and tracking quality, 149 player-match performances qualified. Aggregating recurring identifiers produced a comparison population of 108 unique players. Raw SkillCorner tracking is not distributed with the project.

## 6. Validation

Validation tests signal behaviour rather than whether well-known attackers rank highly. Twelve synthetic scenarios isolate no reaction, a single closing defender, multiple collapsing defenders, penalty-area crowding, whole-block movement, ball-following, counterattacks, harmless goalkeeper possession, far-side defender pinning, and irrelevant off-ball states. These scenarios produced 32 passing behavioural assertions within a 39-test repository suite.

A complete-match audit reviewed two attackers and one central midfielder from each team. High-, medium-, low-, and excluded moments were rendered with player positions, ball movement, defender velocities, proximity zones, defensive centroid, committed defenders, eligibility reasons, and confidence status. Short sequences around selected peaks supported movement review rather than reliance on static screenshots.

Multi-match calibration compared normalized metrics rather than total Raw Gravity. Failure-mode tests examined crowding, goal proximity, possession volume, eligible minutes, set plays, extrapolation, block speed, and involvement duration. Seven parameter variants changed proximity, closing, displacement, player-directed reaction, extrapolation weight, radius thresholds, and active-zone eligibility.

## 7. Results

The strongest evidence is behavioural ordering. Synthetic no-reaction states produce approximately zero Raw Gravity; one approaching defender produces a positive signal; and multiple defenders collapsing produce a higher signal. Excluded defensive frames do not lower eligible-frame averages. Visual review also found high-scoring moments in which several defenders visibly converged on the selected player.

Representative reviewed examples are shown below:

| Reviewed moment | Raw Gravity | Expected Gravity | Above Expectation | Committed defenders | Interpretation |
|---|---:|---:|---:|---:|---|
| High-Gravity on-ball collapse | 3.076 | 0.926 | +2.150 | 5 | Multiple defenders converged on the carrier |
| Relevant off-ball involvement | 0.696 | 0.603 | +0.093 | 2 | Forward remained influential 18.2 m from the ball |
| Low-Gravity eligible attack | 0.178 | 0.385 | -0.207 | 0 | Valid attacking frame with little defensive commitment |
| Excluded non-attacking moment | N/A | N/A | N/A | N/A | Team not in possession; no score assigned |
| Reviewed set-play risk | 3.677 | 1.267 | +2.410 | 8 | Genuine congestion but uncertain player-specific causation |

Normalized performance metrics were not driven simply by sample volume: eligible minutes and Gravity per involvement had correlation `r = 0.049`. Low-confidence positions represented only 0.32% of sampled top-five-percent frames. Sensitivity testing produced Spearman rank correlations from 0.886 to 1.000 and top-timestamp Jaccard overlap from 0.877 to 1.000 across the reviewed subset. These results support local stability, while remaining too limited for universal calibration.

## 8. Model Risk

The principal risk is overinterpreting a small and selected sample. Ten matches cannot establish league-independent score bands, and broadcast coverage introduces selection bias in which positions are directly observed. Published percentiles are conditional on this comparison population.

Natural crowding remains a meaningful confounder: local defensive density and Raw Gravity had correlation `r = 0.555`. Set plays accounted for 5.9% of sampled eligible frames but 10.8% of the highest five percent. Crowded goalmouths can therefore produce false positives in player-specific attribution even when physical attention is genuinely high.

The opposite failure is also possible. A stationary defender pinned by a winger may represent real tactical influence but produce less movement evidence than a rapidly closing defender. The movement-heavy design can understate this form of marking.

Extrapolated tracking reduces certainty for off-screen players. Confidence weighting and low-confidence reporting mitigate this issue but cannot recover missing information. The rule-based Expected Gravity baseline is also miscalibrated: all 149 qualifying player-match performances had negative average Gravity Above Expectation. Raw Gravity remains usable as a physical signal, but the expectation diagnostic requires held-out calibration before strong comparative interpretation.

Finally, parameter stability within one provider does not establish cross-league or cross-provider generalization. Tracking frequency, tactical style, pitch conventions, and observation quality may all change the signal distribution. These are model-risk controls to be tested, not assumptions to be ignored.

## 9. Commercial or Product Potential

Potential uses include scouting support, tactical analysis, broadcast explanations, player evaluation, fan-facing analytics, and research into undervalued off-ball impact. The signal could identify attackers who consistently consume defensive resources without receiving conventional statistical credit. It could also help explain why particular teammates receive more space.

Commercial readiness has not been established. A production product would require larger licensed datasets, role-specific benchmarks, stronger Expected Gravity calibration, faster sequence review, and evidence that the signal improves decisions beyond existing metrics.

## 10. Next Test

The most valuable next experiment is predictive validation. For every eligible involvement, test whether higher Raw Gravity or Gravity Above Expectation predicts useful attacking outcomes over the following 5–10 seconds: increased expected threat, box entries, line-breaking passes, shots, or valuable teammate receptions.

The design should compare otherwise similar contexts and evaluate out of sample. If high-Gravity involvements consistently precede better downstream opportunities for teammates, the measure would move from plausible defensive-reaction detection toward evidence of incremental attacking value.

## 11. Conclusion

Football Gravity is a validated research prototype and a demonstration of translating an ambiguous qualitative idea—“this player attracts defenders”—into an interpretable quantitative signal. The current model detects controlled defensive collapses, survives modest parameter changes, excludes irrelevant phases, and exposes its confidence and failure modes.

It does not yet prove causal player value or support universal rankings. Its contribution is narrower and credible: a transparent framework for measuring defensive attention that conventional outcome statistics largely omit, together with a clear path for testing whether that signal predicts subsequent attacking value.
