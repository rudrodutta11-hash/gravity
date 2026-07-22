# Football Gravity

[![tests](https://github.com/rudrodutta11-hash/gravity/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/rudrodutta11-hash/gravity/actions/workflows/tests.yml)

Football Gravity is an interpretable spatiotemporal model for measuring how defenders react to attacking players using professional tracking data.

It translates an ambiguous tactical idea—defensive attention—into auditable geometric, movement, confidence, and attacking-context features.

**Python · NumPy · pandas · scikit-learn · multi-agent tracking · statistical validation**

![High-Gravity on-ball example](docs/assets/high-gravity-on-ball.png)

## At a glance

- **10** professional A-League matches
- **149** qualifying player-match performances
- **108** unique players
- **66** automated tests
- **12** synthetic tactical scenarios
- **32** behavioural assertions

## Current status

> **Empirically evaluated research prototype.** Football Gravity measures observed defensive reaction; it is not a universal player rating, a causal estimate, or a production scouting system.

### Demonstrated

- Detects defender convergence, closing, zone entry, attachment, and movement consistent with player-directed attention.
- Separates eligible attacking states from non-applicable defensive or harmless-possession frames.
- Measures on-ball and relevant off-ball defensive attention.
- Discounts ordinary whole-block movement through block-relative displacement and player-versus-ball comparisons.
- Preserves frame-, defender-, involvement-, and confidence-level explanations.
- Supports sample-relative comparisons within the available SkillCorner population.
- Passes synthetic, behavioural, sensitivity, leakage, matched-context, FDR, and leave-one-match-out checks.

### Empirical findings

- A leakage-controlled forward-outcome diagnostic found **negative**, not positive, associations with immediate ball progression, pitch-value change, and teammate reception in space within this sample.
- A separate observational teammate-space diagnostic found a **provisional association with teammate-space geometry**, including greater maximum teammate separation, a small reduction in local 5 m defensive density, and a defender-reallocation proxy.
- Passing-lane openness did **not** improve in the controlled teammate-space model and was negative in the matched comparison.

### Still experimental

- Expected Gravity calibration.
- Stationary marking and far-side pinning.
- Causal attribution of teammate space to one attacker.
- Role-specific and cross-league score calibration.
- Out-of-sample prediction and cross-provider robustness.
- Universal player ratings and production scouting use.

## Quick start

Python 3.10 or newer is required.

```bash
git clone https://github.com/rudrodutta11-hash/gravity.git
cd gravity
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest -q
./scripts/fetch_demo_data.sh
./scripts/run_demo.sh
```

The fetch step downloads approximately 102 MB of public tracking data. The demo
analyzes G. May (`player_id=38673`) in match `2015213` and writes git-ignored
outputs to `outputs/demo/`.

Equivalent direct command:

```bash
python run_analysis.py \
  --provider skillcorner \
  --skillcorner-root data/skillcorner \
  --match-id 2015213 \
  --player-id 38673 \
  --output outputs/demo \
  --demo-media \
  --compact-output
```

Expected outputs include `summary.json`, `frame_metrics.csv`, `involvements.csv`, `report.md`, `demo_pitch_snapshot.png`, and `demo_sequence.gif`. Remove `--compact-output` only when the potentially large defender-level audit table is needed.

## The problem

Goals, assists, xG, xA, dribbles, and progression describe actions or outcomes. They do not directly record a full-back staying attached to a winger, a second defender collapsing on a receiver, or a centre-back leaving the defensive line to track a run.

Football Gravity measures movement consistent with that defensive burden. It does not assume that nearby defenders were caused by the selected player: ordinary congestion, the ball, set plays, and collective defensive movement are explicit model risks.

## Core modelling intuition

At each 10 Hz frame, configurable 3 m, 5 m, 8 m, and 12 m zones surround the selected attacker. The model records which defenders are inside, entering, or leaving; their closing speed; whether they move more toward the player than the ball; their displacement relative to the defensive block; and tracking confidence.

Gravity is evaluated only during eligible attacking states. Defensive frames, uncertain possession, the ball being out of play, and harmless circulation are **not applicable**, rather than zero or negative. Off-ball players remain eligible when they occupy the active attacking structure, threaten a run, or retain defender attachment.

The user-facing score is **Raw Gravity**, which is non-negative. **Expected Gravity** is a separate non-negative contextual baseline. **Gravity Above Expectation** is the signed diagnostic `Raw Gravity − Expected Gravity`; a negative residual is not negative physical Gravity.

## Mathematical method

For defender position \(d_t\) and attacker position \(p_t\), define the defender-to-attacker vector and its unit direction:

\[
r_t=p_t-d_t, \qquad \hat r_t=\frac{r_t}{\lVert r_t\rVert}.
\]

The defender's smoothed velocity \(v_{d,t}\) is projected onto that direction:

\[
c_{p,t}=v_{d,t}\cdot\hat r_t.
\]

Positive \(c_{p,t}\) means movement toward the attacker. Applying the same projection toward the ball yields \(c_{b,t}\), which helps distinguish ball-following from player-directed movement. The implementation is in [`src/attention.py`](src/attention.py).

Distance contributes through exponential decay:

\[
P_{d,t}=\exp\left(-\frac{\lVert r_t\rVert}{\sigma}\right).
\]

The reaction coefficient \(R_{d,t}\in[0,1]\) is a configurable weighted average of bounded closing, recent distance reduction, player-versus-ball direction, recent engagement, block-relative displacement, possession, post-release following, and zone-entry components. It is an interpretable heuristic, not a derived truth or an estimate of defender intent.

Individual attention is:

\[
A_{d,t}=\operatorname{clip}\left(
P_{d,t}\,M^{velocity}_{d,t}\,R_{d,t}\,M^{displacement}_{d,t},
0,A_{max}
\right).
\]

Detected positions receive weight `1.0`; extrapolated positions receive a configurable default weight of `0.65`. Frame-level Raw Gravity is:

\[
G^{raw}_t=\sum_d w_{d,t}A_{d,t}\ge 0.
\]

Block-relative displacement compares each defender with the contemporaneous centroid and a trailing structural baseline; see [`src/displacement.py`](src/displacement.py). Eligibility is implemented in [`src/gravity.py`](src/gravity.py), configuration and thresholds in [`src/config.py`](src/config.py), and temporal grouping in [`src/involvements.py`](src/involvements.py).

Reaction weights, thresholds, commitment rules, and Expected Gravity are configurable modelling choices. They should not be interpreted as football laws.

## Data and architecture

Phase 1 uses [SkillCorner Open Data](https://github.com/SkillCorner/opendata): broadcast-derived 10 Hz tracking for 10 Australian A-League matches from 2024/25. Raw tracking is not committed. The fetch script downloads one public demo match into a git-ignored directory; attribution and upstream terms are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

```mermaid
flowchart LR
    A[Tracking data] --> B[Provider adapter]
    B --> C[Coordinate normalization]
    C --> D[Motion estimation]
    D --> E[Eligibility filtering]
    E --> F[Spatial features]
    F --> G[Gravity calculation]
    G --> H[Involvement aggregation]
    H --> I[Validation and reporting]
```

[`SkillCornerAdapter`](src/adapters/skillcorner.py) converts provider JSON into the internal format defined in [`src/adapters/base.py`](src/adapters/base.py). The Gravity engine is provider-independent.

## Validation

Validation tests behaviour, not whether recognizable attackers rank highly:

1. Twelve synthetic tactical scenarios test no reaction, one closer, multiple collapsers, crowding, collective shifting, counters, goalkeeper circulation, far-side pins, and excluded states.
2. Thirty-two behavioural assertions test non-negativity, ordering, eligibility, confidence handling, and tactical edge cases.
3. Complete-match and multi-match visual audits include high-, medium-, low-, excluded, and known-risk moments.
4. Seven parameter perturbations test ranking and timestamp stability without retuning the core formula.
5. Eighteen predictive-specific tests cover leakage boundaries, possession windows, orientation, event-team filtering, synthetic positive/null recovery, possession clustering, and report classification.
6. Nine teammate-space tests cover geometry, persistence, overlap attribution, matched-context integrity, known-positive/null recovery, and conservative evidence classification.

Run the suite with:

```bash
python -m pytest -q
python run_synthetic_validation.py --output outputs/synthetic_validation
```

## Results

### Defensive-attention behaviour

- Synthetic no-reaction states produce approximately zero Raw Gravity; one approaching defender is positive; multiple collapsing defenders score higher.
- All seven sensitivity variants were stable in the reviewed subset: Spearman rank correlation ranged from `0.886` to `1.000`.
- Eligible minutes and Gravity per involvement had correlation `r = 0.049`, supporting normalized rather than total-volume comparisons.
- Natural crowding remains a confounder (`r = 0.555` with Raw Gravity), and set plays are enriched among extreme frames.
- The current rule-based Expected Gravity baseline is miscalibrated: all 149 qualifying performances had negative average Gravity Above Expectation.

### Forward-outcome diagnostic

A leakage-controlled experiment tested whether higher Gravity predicted improved outcomes after an involvement ended. Across **11,867 analyzable involvements** and **2,238 possession clusters**, all three preregistered controlled associations were statistically significant after FDR correction and negative:

| Primary outcome | Controlled coefficient | 95% CI | BH-adjusted p | Open-play coefficient | LOMO sign stability |
|---|---:|---:|---:|---:|---:|
| Five-second ball progression | -0.6254 | [-0.9973, -0.2534] | 0.0029 | -0.5730 | 100% |
| Ten-second pitch-value proxy | -0.00665 | [-0.01130, -0.00200] | 0.0076 | -0.00523 | 100% |
| Ten-second teammate reception in space | -0.06369 log-odds | [-0.11611, -0.01127] | 0.0172 | -0.07587 | 100% |

This does **not** establish that Gravity causes worse outcomes. It suggests the metric may peak in difficult or congested situations where defenders successfully constrain the attack. Gravity should therefore be interpreted as defensive burden or resource concentration—not a standalone attacking-value or positive-outcome metric. See [`results/predictive_value/`](results/predictive_value/README.md).

**Experiment classification: `evidence_against_positive_outcome_hypothesis`.**
The result is evidence against the hypothesis that higher Gravity predicts
improved immediate attacking outcomes; it is not evidence that Gravity causes
worse outcomes.

### Teammate-space diagnostic

An observational diagnostic evaluated teammate-space geometry and
defender-reallocation proxies around **16,228 involvements**, **2,628
possession clusters**, and **160,980 teammate observations**. Per
one-standard-deviation increase in Gravity, controlled estimates included:

- `+0.185 m` maximum teammate nearest-defender gain, 95% CI `[0.163, 0.207]`;
- `+0.007` mean reduction in defenders within 5 m, 95% CI `[0.003, 0.012]`—statistically detectable but small in magnitude;
- `+0.229` overlap-adjusted defender-reallocation proxy, 95% CI `[0.218, 0.240]`;
- `+0.265` log-odds for the attributed measurable-space criterion, 95% CI `[0.215, 0.314]`.

The passing-lane openness proxy was null in the controlled model (`-0.028 m`, 95% CI `[-0.115, 0.059]`) and negative in matched comparisons. The binary criterion and defender-reallocation proxy partly reuse Gravity contributor identification, so the independent nearest-defender and density outcomes carry greater evidential value. The evidence classification is **`provisional_support`**, not proof of causality, useful space, or player value. See [`results/space_creation/`](results/space_creation/README.md).

## Example outputs

| Example | Interpretation |
|---|---|
| [High-Gravity on-ball](docs/assets/high-gravity-on-ball.png) | Several defenders converge around the carrier. |
| [Relevant off-ball](docs/assets/relevant-off-ball.png) | The forward remains attached to defenders away from the ball. |
| [Low-Gravity eligible](docs/assets/low-gravity-eligible.png) | Valid attacking involvement with little committed attention. |
| [Excluded frame](docs/assets/excluded-non-attacking.png) | Non-attacking frame is not scored. |
| [Known set-play risk](docs/assets/known-false-positive-set-play.png) | Genuine congestion with uncertain player-specific attribution. |

## Known limitations

- Ten matches cannot establish competition-independent norms or universal rankings.
- Broadcast tracking includes extrapolated, missing, and occasionally misidentified positions.
- Natural crowding, goal proximity, and set plays can resemble player-specific attraction.
- Stationary pins and zonal occupation can be understated by a movement-heavy signal.
- Expected Gravity needs held-out calibration.
- Repeated possessions and shared team outcomes create dependence that clustering only partly addresses.
- The teammate-space study is observational; matched comparisons do not identify causality.
- No result establishes out-of-sample prediction, commercial readiness, player quality, or market undervaluation.

See [`MODEL_CARD.md`](MODEL_CARD.md) for the intended-use and model-risk statement.

## Future work

- Validate on larger held-out tracking datasets and additional providers.
- Improve Expected Gravity calibration with held-out role- and context-specific baselines.
- Refine teammate-space geometry and defender-reallocation proxies without shared-feature circularity.
- Improve stationary off-ball marking and far-side pin detection.
- Build role-specific score bands with uncertainty intervals.
- Test cross-provider and cross-league robustness.
- Add video synchronization for faster expert review.
- Evaluate genuine out-of-sample performance without treating Gravity as a causal effect.

## Repository structure

```text
gravity/
├── run_analysis.py
├── run_predictive_value.py
├── run_space_creation_validation.py
├── src/                         # model, adapters, validation, reporting
├── tests/                       # 66 automated tests
├── scripts/                     # demo download and reproduction
├── docs/                        # memo, model-risk and resume guidance
├── docs/assets/                 # selected lightweight visuals
├── results/                     # aggregate public evidence only
├── data/                        # catalogue and raw-data instructions
├── MODEL_CARD.md
└── THIRD_PARTY_NOTICES.md
```

## Reproducing the broader studies

The demo requires only one public match. Reproducing the complete predictive and teammate-space studies requires a legal local copy of all 10 SkillCorner matches plus the calibration outputs described in [`results/README.md`](results/README.md). The large row-level validation tables remain git-ignored; lightweight aggregate summaries and exact specifications are published under `results/`.

## Attribution

Football Gravity was created by **Rudro Dutta** and is released under the [MIT License](LICENSE).

Phase 1 uses [SkillCorner Open Data](https://github.com/SkillCorner/opendata). Credit: **SkillCorner — broadcast tracking data and associated open-data materials.** This independent project is not affiliated with or endorsed by SkillCorner. If you use or discuss the project, preserve the attribution and cite [`CITATION.cff`](CITATION.cff).
