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

> **Empirically evaluated tracking-analytics prototype.** Football Gravity turns defensive reaction into an auditable signal for tactical review, research, and sample-relative player analysis.

### Demonstrated

- Detects defender convergence, closing, zone entry, attachment, and movement consistent with player-directed attention.
- Separates eligible attacking states from non-applicable defensive or harmless-possession frames.
- Measures on-ball and relevant off-ball defensive attention.
- Discounts ordinary whole-block movement through block-relative displacement and player-versus-ball comparisons.
- Preserves frame-, defender-, involvement-, and confidence-level explanations.
- Supports sample-relative comparisons within the available SkillCorner population.
- Passes synthetic, behavioural, sensitivity, leakage, matched-context, FDR, and leave-one-match-out checks.

### Empirical findings

- Raw Gravity identifies defensive convergence and resource concentration with stable rankings across the tested parameter variants.
- A leakage-controlled downstream diagnostic clarified the product definition: Gravity measures defensive burden, while the attack's ability to exploit that burden is a separate analytical layer.
- A separate teammate-space diagnostic found a **provisional association with teammate-space geometry**, including greater maximum teammate separation, reduced local 5 m defensive density, and a defender-reallocation proxy. The next validation phase adds independent space-quality targets, expert labels, and held-out matches.

### In active development

- Held-out calibration of the optional Expected Gravity baseline.
- Stronger stationary-marking and far-side-pinning features.
- Role-specific and cross-league score calibration.
- A separate Gravity Exploitation layer for downstream attacking value.
- Cross-provider testing and expert-labelled sequence evaluation.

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

Football Gravity measures movement consistent with that defensive burden. Ball-relative direction, defensive-block movement, attacking-state eligibility, and confidence weighting help separate player-directed reactions from ordinary tactical context.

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
3. Complete-match and multi-match visual audits include high-, medium-, low-, excluded, and contextual stress-test moments.
4. Seven parameter perturbations test ranking and timestamp stability without retuning the core formula.
5. Eighteen predictive-specific tests cover leakage boundaries, possession windows, orientation, event-team filtering, synthetic positive/no-effect recovery, possession clustering, and report classification.
6. Nine teammate-space tests cover geometry, persistence, overlap attribution, matched-context integrity, known-positive/no-effect recovery, and conservative evidence classification.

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
- Context audits identified defensive density and set plays as important segmentation variables; context-specific reporting is part of the current development roadmap.
- Expected Gravity is retained as an experimental secondary baseline while held-out calibration is developed. Raw Gravity remains the non-negative headline measure.

### Defensive burden and outcome conversion

A leakage-controlled study covering **11,867 analyzable involvements** and **2,238 possession clusters** tested how defensive burden relates to the next phase of the attack. The findings sharpened the model's interpretation: high-Gravity moments frequently occur when a defence has concentrated resources and successfully constrained the immediate action.

This creates a useful two-layer product direction:

- **Defensive Gravity:** how much defensive attention and structural commitment a player attracts.
- **Gravity Exploitation:** how effectively the player or team converts that attention into subsequent attacking value.

The first layer is implemented and validated in this repository; the second is a defined follow-on workstream. Full coefficients, confidence intervals, robustness checks, and interpretation are preserved in [`results/predictive_value/`](results/predictive_value/README.md).

### Teammate-space diagnostic

An observational diagnostic evaluated teammate-space geometry and
defender-reallocation proxies around **16,228 involvements**, **2,628
possession clusters**, and **160,980 teammate observations**. Per
one-standard-deviation increase in Gravity, controlled estimates included:

- `+0.185 m` maximum teammate nearest-defender gain, 95% CI `[0.163, 0.207]`;
- `+0.007` mean reduction in defenders within 5 m, 95% CI `[0.003, 0.012]`—statistically detectable but small in magnitude;
- `+0.229` overlap-adjusted defender-reallocation proxy, 95% CI `[0.218, 0.240]`;
- `+0.265` log-odds for the attributed measurable-space criterion, 95% CI `[0.215, 0.314]`.

These results provide **provisional support** for a relationship between Gravity and teammate-space geometry. The next development step is to strengthen independent space-quality measures and connect them to a separate exploitation layer. Full specifications and robustness results are available in [`results/space_creation/`](results/space_creation/README.md).

## Example outputs

| Example | Interpretation |
|---|---|
| [High-Gravity on-ball](docs/assets/high-gravity-on-ball.png) | Several defenders converge around the carrier. |
| [Relevant off-ball](docs/assets/relevant-off-ball.png) | The forward remains attached to defenders away from the ball. |
| [Low-Gravity eligible](docs/assets/low-gravity-eligible.png) | Valid attacking involvement with little committed attention. |
| [Excluded frame](docs/assets/excluded-non-attacking.png) | Non-attacking frame is not scored. |
| [High-density set play](docs/assets/known-false-positive-set-play.png) | Crowded attacking state used to stress-test contextual controls. |

## Current development roadmap

- Expand calibration beyond the initial 10-match comparison population.
- Add role-, phase-, density-, and set-piece-specific normalization.
- Complete held-out calibration of Expected Gravity.
- Strengthen stationary pinning and persistent off-ball marking signals.
- Extend the teammate-space study with independent space-quality measures.
- Add expert-labelled involvements, cross-provider testing, and player-level uncertainty intervals.

See [`MODEL_CARD.md`](MODEL_CARD.md) for the intended-use and model-governance statement.

## Repository structure

```text
gravity/
├── run_analysis.py
├── run_predictive_value.py
├── run_space_creation_validation.py
├── src/                         # model, adapters, validation, reporting
├── tests/                       # 66 automated tests
├── scripts/                     # demo download and reproduction
├── docs/                        # memo, model-governance and resume guidance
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
