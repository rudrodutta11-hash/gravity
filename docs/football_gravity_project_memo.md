# Football Gravity: project memo

## 1. Executive summary

Football Gravity is an interpretable quantitative research prototype for measuring defensive attention in football. Conventional statistics describe actions and outcomes; this project asks a different question: how much defensive movement and structural commitment is concentrated around a particular attacker?

The model converts 10 Hz tracking coordinates into defender-to-attacker geometry, closing velocity, player-versus-ball direction, block-relative displacement, confidence-weighted attention, and attacking involvement windows. Raw Gravity is non-negative and auditable at defender, frame, and sequence level.

The evidence supports three complementary conclusions. First, the model detects movement consistent with defensive closing and commitment, with synthetic, behavioural, visual, and sensitivity support. Second, a leakage-controlled downstream study established that defensive burden and subsequent attacking conversion are distinct quantities—a useful product boundary rather than a single blended rating. Third, a separate teammate-space diagnostic found provisional associations with maximum teammate separation, local 5 m defensive density, and a defender-reallocation proxy. Together, these results support an interpretable research prototype with a clear roadmap toward broader calibration and product testing.

## 2. Problem

Goals, assists, xG, xA, dribbles, and progression are useful but primarily ball-centric. They can miss a winger holding a full-back away from the play, a receiver drawing two defenders before making an ordinary pass, or a striker moving a centre-back without receiving the ball.

This creates an attribution gap. The attack may benefit from scarce defensive resources being concentrated on one player, yet the event record assigns credit only to the subsequent action. Football Gravity is intended to measure the defensive burden itself before asking whether that burden produces value.

## 3. Hypothesis

The core hypothesis is:

> Tracking-derived defensive attraction contains information about attacking influence that is not fully represented by conventional event statistics.

This is deliberately broader than “high Gravity predicts the next shot.” A player may score highly because defenders have already constrained a difficult situation. The project therefore distinguishes detection of defensive reaction, immediate outcomes, and potential reallocation of teammate space.

## 4. Signal construction

For each defender, the model calculates a relative-position vector to the selected attacker and normalizes it into a unit direction. Projecting the defender’s smoothed velocity onto that direction with a dot product yields signed closing velocity: positive values mean movement toward the player.

Distance enters through exponential decay. Configurable 3 m, 5 m, 8 m, and 12 m zones record defenders inside, entering, or leaving. Movement toward the player is compared with movement toward the ball so ordinary ball pressure does not automatically become player-specific attention.

The reaction heuristic also includes recent distance reduction, ball engagement, post-release following, zone entry, possession, and displacement relative to the moving defensive centroid and a trailing structural baseline. These weights and thresholds are interpretable modelling choices, not estimates of true intent.

Detected coordinates receive full weight. Extrapolated positions receive a configurable default weight of 0.65, while missing and low-confidence states remain visible in exported diagnostics.

Gravity is evaluated only during meaningful attacking phases. Frames in which the team is defending, possession is uncertain, play is inactive, or the selected attacker is outside the relevant structure are marked not applicable rather than low or negative. Adjacent eligible frames are grouped into involvement windows.

Raw Gravity is the non-negative confidence-weighted sum of defender attention. Expected Gravity is a separate contextual baseline. Gravity Above Expectation is their signed difference and is not the primary player score.

## 5. Data

Phase 1 uses SkillCorner Open Data: broadcast-derived tracking at 10 frames per second for 10 Australian A-League matches from 2024/25. The sample includes match metadata, identities, player and ball coordinates, possession, phases, dynamic events, pitch dimensions, and detected-versus-extrapolated status.

The calibration inspected 193 player-match candidates. Configurable thresholds for playing time, eligible attacking minutes, involvement count, and tracking confidence produced 149 qualifying player-match performances representing 108 unique player IDs. Raw tracking is not distributed with the repository.

## 6. Validation

The current repository contains 66 passing automated tests. Eighteen are predictive-specific and nine are teammate-space-specific. Twelve synthetic tactical scenarios produced 32 behavioural assertions covering no reaction, single and multiple closers, crowding, whole-block shifts, counterattacks, harmless goalkeeper possession, far-side pins, confidence, and excluded states.

Complete-match and multi-match audits rendered high-, medium-, low-, excluded, and contextual stress-test moments. Seven parameter variants produced Spearman rank correlations from 0.886 to 1.000 in the reviewed subset. Leakage checks enforce a strict boundary between Gravity construction and future outcomes. Controlled models use possession-cluster-robust uncertainty, FDR correction for preregistered primary outcomes, open-play-only variants, and leave-one-match-out refits.

The teammate-space study additionally used within-match/team/state nearest-neighbour matching, overlap-adjusted defender attribution, stationary and far-side flags, and 85 visual audit images spanning supportive and contradictory cases.

## 7. Results

### Detection claim

Synthetic no-reaction states produce approximately zero Raw Gravity; one approaching defender produces a positive value; and multiple collapsing defenders score higher. Visual review contains genuine convergence and off-ball attachment examples. Eligible minutes and Gravity per involvement had correlation `r = 0.049`, while sensitivity variants remained locally stable.

Context audits identified defensive density and set plays as important segmentation variables. Context-specific score bands are therefore part of the next calibration stage. Expected Gravity is retained as an experimental secondary baseline while held-out, role-aware calibration is developed; Raw Gravity remains the headline output.

### Defensive burden and outcome conversion

The forward diagnostic began with 16,238 qualifying involvement inputs. Of these, 11,867 had at least one future possession frame, producing 47,439 outcome windows across 2,238 possession clusters. All 30 leave-one-match-out primary refits were present.

The controlled results were consistent across open-play specifications and leave-one-match-out refits. High-Gravity moments frequently appeared in situations where the defence had concentrated resources and successfully constrained the next action.

This sharpened the product definition. **Defensive Gravity** measures the attention and structural commitment attracted by a player; **Gravity Exploitation** is the proposed follow-on layer measuring how effectively that attention is converted into subsequent attacking value.

The complete coefficient table, confidence intervals, FDR adjustment, and robustness results remain available in the technical predictive-value report.

### Observational teammate-space diagnostic

The separate study analyzed 16,228 involvement windows, 2,628 possession clusters, and 160,980 teammate observations. Per one-standard-deviation increase in Gravity, the controlled maximum teammate nearest-defender gain was `+0.185 m` (95% CI `[0.163, 0.207]`); mean 5 m density reduction was `+0.007` defenders (`[0.003, 0.012]`), statistically detectable but small in magnitude; and the overlap-adjusted defender-reallocation proxy increased by `0.229` (`[0.218, 0.240]`). The attributed binary space criterion increased by `0.265` log-odds (`[0.215, 0.314]`). Positive signs held in open play and all ten leave-one-match-out refits.

The study provides `provisional_support` for an in-sample relationship between Gravity and teammate-space geometry. Development now focuses on independent space-quality targets, expert-labelled responsibility, and integration with the proposed Gravity Exploitation layer. Full proxy-level results and robustness checks remain available in the technical report.

## 8. Development priorities and model governance

The next development priorities are broader held-out data, role- and phase-specific normalization, stronger stationary-marking features, expert-labelled responsibility, and contextual calibration of Expected Gravity. Confidence weighting already keeps detected and extrapolated tracking visible and configurable.

The repository preserves contradictory and low-confidence cases for model governance and review. These cases will seed a blinded expert-labelled error taxonomy, with separate categories for natural congestion, stationary attachment, far-side pinning, uncertain tracking, and successful defensive constraint. Expansion beyond the initial 10-match comparison population is the next step toward league- and provider-level calibration.

## 9. Commercial or product potential

Potential applications include scouting support, tactical analysis, broadcast explanation, fan analytics, and research into off-ball defensive burden. The model’s interpretability may be useful where users need to trace a score to specific defenders and movements.

A commercial development path would combine licensed multi-league data, faster processing, role-specific calibration, expert-labelled sequences, and decision-focused evaluation against existing tools.

## 10. Next test

The most valuable next experiment is a genuinely held-out replication on a larger tracking sample. It should freeze the current Gravity and teammate-space specifications, evaluate independent geometric outcomes on unseen matches, stratify by role and phase, and test cross-provider robustness. Expert annotations of defender responsibility would help determine whether nearest-player and zone attribution correspond to tactical intent.

The downstream diagnostic should remain the foundation for a separate Gravity Exploitation layer rather than being used to retune the defensive-attention signal.

## 11. Conclusion

Football Gravity is an empirically evaluated and visually audited research prototype. Its strongest contribution is methodological: it translates a qualitative tactical claim into a transparent signal, separates physical attention from contextual expectation, preserves uncertainty, and defines a reproducible path from model research to product testing.

Within this 10-match sample, the model detects movement consistent with defensive attention and shows a provisional association with teammate-space geometry. The next stage adds held-out calibration, expert-labelled tactical review, and a separate measure of how effectively defensive attention is converted into attacking value.
