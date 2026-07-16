# Football Gravity: Project Memo

## 1. Executive Summary

Football Gravity is a quantitative research prototype that attempts to measure defensive attention in football. Conventional outcome statistics record what happens to the ball but often miss what an attacker causes defenders to do. A player may create value by drawing a second defender, pulling a full-back out of the defensive line, or pinning an opponent away from the ball. Those reactions can create space for teammates without producing a shot, assist, or even a touch.

The model converts tracking data into a non-negative Raw Gravity signal. It separately estimates Expected Gravity for the same context and reports Gravity Above Expectation as a signed diagnostic. Defensive and irrelevant frames are not scored, preventing non-attacking match time from reducing an attacking-impact metric.

Current evidence covers 10 professional A-League matches, 149 qualifying player-match performances, and 108 unique players from SkillCorner Open Data. Validation includes 39 automated tests, 12 synthetic tactical scenarios, 32 behavioural assertions, sequence review, confidence controls, failure-mode analysis, and parameter sensitivity.

## 2. Problem

Goals and assists are sparse and outcome-dependent. Expected goals and expected assists improve the description of chance quality, while dribble and progression statistics describe earlier actions, but all remain primarily ball-centric.

This creates an attribution gap. An attacker can receive between the lines, cause two defenders to collapse, and make a statistically ordinary pass that releases a teammate. A winger can hold width and prevent a full-back from helping elsewhere without touching the ball. A striker’s run can move a centre-back and open a receiving lane, while event data records only the teammate’s action.

Football Gravity instead focuses on the scarce defensive resources consumed by an attacker: positioning, movement, and attention.

## 3. Hypothesis

The central hypothesis is:

> **Tracking-derived defensive attraction contains incremental information about a player’s attacking influence.**

The hypothesis does not assume that every nearby defender is reacting to the selected player. It requires evidence in movement, direction, structural displacement, and attacking context.

## 4. Signal Construction

For each tracking frame, the model calculates a relative-position vector from every defender to the selected attacker. Dividing by its length produces a unit direction vector. The defender’s velocity is projected onto that direction using a dot product: a positive result is closing velocity toward the attacker, while a negative result indicates movement away.

Distance is converted into an exponential proximity score, allowing defensive influence to decay smoothly. Configurable 3 m, 5 m, 8 m, and 12 m zones separately record defenders inside, entering, or leaving the attacker’s space.

Movement toward the attacker is compared with movement toward the ball. This prevents a defender closing the ball from automatically being interpreted as reacting to an off-ball player. The reaction heuristic also considers recent distance reduction, zone entry, possession, recent ball engagement, post-release following, and displacement from the defender’s expected position.

Displacement is evaluated relative to nearby teammates and the defensive-team centroid, helping distinguish one defender abandoning the block from an ordinary whole-team shift.

On-ball frames are evaluated only during meaningful attacking possession or transition. Off-ball frames remain eligible when a player pins a defender, threatens a run, or occupies an advanced lane. Defensive, uncertain, out-of-play, and irrelevant frames are marked not applicable rather than zero or negative and are excluded from averages.

Direct observations receive full reliability; extrapolated positions receive a configurable default weight of 0.65. Outputs preserve confidence, detection, missing-defender, and low-confidence indicators.

Raw Gravity is the non-negative, confidence-weighted sum of defender attention. Expected Gravity is a separate non-negative baseline based on location, possession, density, transition, player speed, and block motion. Gravity Above Expectation equals Raw minus Expected and may be negative without implying negative physical attraction. Adjacent frames are grouped into involvement windows, preventing every tenth of a second from being treated as an independent event.

## 5. Data

Phase 1 uses SkillCorner Open Data: broadcast-derived tracking sampled at 10 frames per second for 10 Australian A-League matches from the 2024/25 season. It includes match and lineup metadata, player and ball coordinates, possession information, pitch dimensions, identifiers, and detected-versus-extrapolated status.

The analysis inspected 193 total-minute candidates. After configurable requirements for playing time, eligible attacking minutes, involvement count, and tracking quality, 149 player-match performances qualified. Recurring identifiers produced a comparison population of 108 unique players. Raw tracking is not distributed with the project.

## 6. Validation

Validation tests signal behaviour rather than whether familiar attackers rank highly. Twelve synthetic scenarios isolate no reaction, one closing defender, multiple collapsing defenders, penalty-area crowding, whole-block movement, ball-following, counterattacks, harmless goalkeeper possession, far-side defender pinning, and irrelevant off-ball states. They produced 32 passing behavioural assertions within a 39-test repository suite.

A complete-match audit reviewed two attackers and one central midfielder from each team. High-, medium-, low-, and excluded moments were rendered with positions, velocities, proximity zones, committed defenders, eligibility reasons, and confidence. Short sequences supported movement review rather than reliance on static screenshots.

Multi-match calibration used normalized metrics rather than total Raw Gravity. Failure-mode tests examined crowding, goal proximity, possession volume, eligible minutes, set plays, extrapolation, block speed, and involvement duration. Seven sensitivity variants changed proximity, closing, displacement, player-directed reaction, extrapolation weight, radius thresholds, and active-zone eligibility.

## 7. Results

The strongest evidence is behavioural ordering. Synthetic no-reaction states produce approximately zero Raw Gravity; one approaching defender produces a positive signal; and multiple collapsing defenders produce a higher signal. Excluded defensive frames do not reduce eligible averages. Visual review found high-scoring moments with visible defensive convergence.

| Reviewed moment | Raw | Expected | Above expected | Committed defenders | Interpretation |
|---|---:|---:|---:|---:|---|
| High-Gravity on-ball collapse | 3.076 | 0.926 | +2.150 | 5 | Multiple defenders converged on the carrier |
| Relevant off-ball involvement | 0.696 | 0.603 | +0.093 | 2 | Forward remained influential 18.2 m from the ball |
| Low-Gravity eligible attack | 0.178 | 0.385 | -0.207 | 0 | Valid attack with little defensive commitment |
| Excluded non-attacking moment | N/A | N/A | N/A | N/A | Team not in possession; no score assigned |
| Reviewed set-play risk | 3.677 | 1.267 | +2.410 | 8 | Genuine congestion; uncertain player-specific cause |

Eligible minutes and Gravity per involvement had correlation `r = 0.049`, suggesting normalized performance was not driven simply by sample volume. Low-confidence positions represented 0.32% of sampled top-five-percent frames. Sensitivity tests produced Spearman rank correlations from 0.886 to 1.000 and top-timestamp Jaccard overlap from 0.877 to 1.000. These findings support local stability but are insufficient for universal calibration.

## 8. Model Risk

The primary risk is overinterpreting a small, selected sample. Ten matches cannot establish league-independent score bands, and broadcast coverage creates observation bias. Published percentiles apply only to this population.

Natural crowding remains a confounder: defensive density and Raw Gravity had correlation `r = 0.555`. Set plays represented 5.9% of sampled eligible frames but 10.8% of the highest five percent. Crowded goalmouths can therefore create false positives in player-specific attribution even when physical attention is genuinely high.

False negatives are also possible. A stationary defender pinned by a winger may represent real influence but produce less movement evidence than a rapid close. The movement-heavy design can understate this type of marking.

Extrapolated tracking reduces certainty for off-screen players. Confidence weighting mitigates but cannot remove this risk. The rule-based Expected Gravity baseline is also miscalibrated: all 149 qualifying performances had negative average Gravity Above Expectation. Raw Gravity remains usable as a physical signal, but the expectation diagnostic needs held-out calibration.

Parameter stability within one provider does not establish cross-league generalization. Tracking frequency, tactical style, and observation quality may change the distribution.

## 9. Commercial or Product Potential

Potential applications include scouting support, tactical analysis, broadcast explanation, player evaluation, fan analytics, and research into undervalued off-ball impact. The signal could identify attackers who consistently consume defensive resources without conventional statistical credit and help explain why teammates receive additional space.

Commercial readiness has not been established. Production would require larger licensed datasets, role-specific benchmarks, better baseline calibration, and proof that the signal improves decisions.

## 10. Next Test

The most valuable next experiment is predictive validation. For every eligible involvement, test whether higher Raw Gravity or Gravity Above Expectation predicts useful outcomes over the following 5–10 seconds: increased expected threat, box entries, line-breaking passes, shots, or valuable teammate receptions.

The experiment should compare similar contexts and evaluate out of sample. Consistent prediction of downstream opportunities would move the measure from defensive-reaction detection toward evidence of incremental attacking value.

## 11. Conclusion

Football Gravity is a validated research prototype and an example of translating an ambiguous qualitative idea—“this player attracts defenders”—into an interpretable quantitative signal. It detects controlled defensive collapses, survives modest parameter changes, excludes irrelevant phases, and exposes confidence and failure modes.

It does not prove causal player value or support universal rankings. Its narrower contribution is a transparent framework for measuring defensive attention that conventional outcome statistics largely omit, together with a clear next test for whether that signal predicts subsequent attacking value.
