# Football Gravity forward-outcome diagnostic

## Research question

Do higher-Gravity attacking involvements predict improved attacking outcomes
over the following 5–10 seconds? This is an in-sample association study, not
out-of-sample prediction and not a causal estimate.

**Planned upgrade:** freeze the current predictor and outcome specifications,
then evaluate them once on unseen matches from another competition or provider.
Expert-labelled tactical sequences and possession-level outcome review will be
added before any predictive or causal claim is considered.

## Leakage boundary

The predictor is the involvement's existing `mean_raw_gravity`, constructed
only through `end_frame`. Every tracking outcome begins at the next frame, and
dynamic events are counted only when their occurrence frame is greater than
`end_frame`. Fixed windows stop at possession loss. No future event, phase
result, or coordinate enters Gravity construction.

## Sample

- 16,238 qualifying involvement inputs;
- 11,867 involvements with at least one future possession frame;
- 47,439 long-form outcome windows;
- 10 matches, 108 player IDs, and 2,238 possession clusters;
- 4,371 involvements excluded because no future possession frame remained;
- three preregistered primary tests in one Benjamini–Hochberg FDR family.

Gravity groups are bottom 25%, middle 50%, and top 25% within match, team, and
on/off-ball state. The existing Gravity formula was not changed.

## Primary outcomes

- **Five-second ball progression:** standardized change in ball x-position
  toward the opponent's goal.
- **Ten-second pitch-value change:** a transparent location-only proxy that
  increases with progress and centrality; it is not a trained xT model.
- **Planned proxy refinement:** benchmark the location-only measure against a
  separately trained, held-out xT surface and report whether conclusions remain
  stable across both value definitions.
- **Ten-second teammate reception in space:** a future SkillCorner
  passing-option event labelled `received_in_space` for a teammate.

All other horizons and outcomes are exploratory.

## Descriptive results

| Horizon | Outcome | Bottom | Middle | Top | Top − bottom | 95% cluster-bootstrap CI |
|---|---|---:|---:|---:|---:|---:|
| 5s | Net ball progression (m) | 2.683 | 1.123 | 0.857 | -1.826 | [-2.817, -0.831] |
| 10s | Pitch-value change proxy | 0.069 | 0.056 | 0.054 | -0.015 | [-0.026, -0.004] |
| 10s | Teammate received in space | 44.67% | 48.14% | 47.03% | +2.37 pp | [-0.89, 5.68] pp |

## Controlled models

Continuous outcomes use linear regression and the binary outcome uses logistic
regression. Coefficients are per one-standard-deviation increase in mean Raw
Gravity. Models control for starting ball location, on/off-ball state,
transition, set play, confidence, duration, role, and match-team fixed effects.
Intervals use possession-cluster-robust standard errors.

| Outcome | Controlled coefficient | 95% CI | n | Events | Raw p | BH-adjusted p | Open-play coefficient | LOMO sign stability |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5s ball progression | -0.62536 | [-0.99730, -0.25343] | 11,854 | — | 0.00098 | 0.00295 | -0.57297 | 100% |
| 10s pitch-value proxy | -0.00665 | [-0.01130, -0.00200] | 11,864 | — | 0.00509 | 0.00764 | -0.00523 | 100% |
| 10s teammate reception in space | -0.06369 log-odds | [-0.11611, -0.01127] | 11,864 | 5,568 | 0.01724 | 0.01724 | -0.07587 | 100% |

Each primary model was refit ten times after removing one match. No coefficient
changed sign. The teammate-reception raw significance was sensitive to omitting
matches `1886347` or `1925299`, although its sign was stable.

**Planned stability check:** expand the number of matches and reception events,
use hierarchical match and player effects, and set a minimum event-count rule
before treating teammate reception as a stable product metric.

## Interpretation

These are not positive findings for immediate attacking value. They do not
show that Gravity improves subsequent attacking outcomes. One plausible
interpretation is that Gravity peaks during difficult, congested, heavily
defended situations where the defence is already constraining the attack.

**Planned product response:** preserve Raw Gravity as the defensive-burden
measure and build Gravity Exploitation as a separate conditional-outcome score,
so high attention and successful attacking conversion can be examined together
without changing the original signal.

The results do not invalidate Gravity as a measure of observed defensive
attention. They do show that defensive burden should not be treated as a
standalone attacking-value metric.

**Planned construct validation:** ask independent football analysts to label
whether high-Gravity sequences represent successful defensive constraint,
attacker-created opportunity, or ordinary congestion, then compare those labels
with both Gravity axes on held-out sequences.

## Limitations and mitigation roadmap

The sample is observational and contains repeated players, overlapping windows,
and shared possession outcomes. Clustering reduces but does not eliminate
dependence. Provider event labels and extrapolated tracking contain error. Role
and tactical controls are coarse. Pitch value is a proxy. FDR correction covers
only the three preregistered primary tests; exploratory results remain subject
to multiple-testing risk.

**Mitigation roadmap:** add non-overlapping possession samples and multi-level
player/match uncertainty; repeat results on detected-only and
confidence-stratified tracking; replace coarse roles with role-by-phase groups;
benchmark the pitch-value proxy against held-out xT; and preregister a smaller
outcome family before external replication.

**Experiment classification: `evidence_against_positive_outcome_hypothesis`.**
The consistently negative, FDR-adjusted primary associations are evidence
against the hypothesis that higher Gravity predicts improved immediate
attacking outcomes. They do not show that Gravity causes worse outcomes and
remain compatible with Gravity measuring defensive burden or congestion. No
reported association establishes causality or out-of-sample predictive
performance.

**Next validation gate:** the classification will be revisited only after the
frozen analysis is run on unseen data. Until then, the result informs product
design by separating attention attracted from attention converted.
