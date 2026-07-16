# Football Gravity

Football Gravity is an interpretable tracking-data model for measuring the defensive attention an attacker attracts. Instead of asking only what a player did with the ball, it asks how defenders changed their positions and movement because of that player.

The current release is a research prototype validated on SkillCorner Open Data. It produces auditable frame-level features, attacking involvement windows, confidence indicators, pitch visuals and provisional sample-relative rankings.

> **Current evidence:** 10 professional matches, 149 qualifying player-match performances, 108 unique players, 39 automated tests, 12 synthetic tactical scenarios and 32 behavioural assertions. Rankings are provisional within the available SkillCorner sample—not universal player ratings.

## Project overview

Defensive attention is economically useful information: it describes how one attacking player consumes scarce defensive resources and changes the space available to teammates. Football Gravity converts that idea into three distinct quantities:

- **Raw Gravity** — observed defensive pull, always non-negative.
- **Expected Gravity** — ordinary attention expected in the same context, also non-negative.
- **Gravity Above Expectation** — `Raw Gravity − Expected Gravity`; a diagnostic that may be positive or negative.

The primary user-facing measure is Raw Gravity or a sample-relative percentile derived from it. A negative Above Expectation value means less attention than the contextual baseline; it never means “negative physical gravity.”

## The problem

Event data records passes, shots, carries and duels. It generally does not record a defender leaving the block to close a winger, a full-back being pinned away from the ball, or a second defender committing early enough to create space elsewhere.

That missing response matters. Two attackers can make the same pass while imposing very different costs on the defence. Football Gravity estimates that cost from spatial relationships and movement.

## Why conventional football statistics miss defensive attention

Most conventional measures are attached to the ball or the final action. Defensive attraction can happen before a touch, after a release, or on the far side of an attack. It can also be confused with ordinary congestion: several stationary defenders in a crowded penalty area do not automatically imply that one attacker caused their presence.

The model therefore considers proximity, closing speed, direction toward player versus ball, zone entries, attachment, displacement from the defensive structure, block motion, attacking context and data quality. Every component is retained in the exported data for inspection.

## Core modelling intuition

At each 10 Hz tracking frame, the selected attacker is surrounded by configurable 3 m, 5 m, 8 m and 12 m zones. The model observes which defenders are inside, entering or leaving those zones and whether they are actively moving toward the attacker.

Attention increases when defenders close distance, enter the player’s space, remain attached, move more toward the player than the ball, or depart from their block-relative position. It is confidence-weighted when tracking positions are extrapolated. Ordinary positional pressure is handled separately by Expected Gravity.

Gravity is evaluated only in an eligible attacking state. Frames where the player’s team is defending, possession is uncertain, the ball is out of play, or the player is outside the active attacking structure are **not applicable**. Relevant off-ball attackers remain eligible when they pin a defender, threaten a forward run or occupy an advanced lane—even when far from the ball.

## Mathematical method

For defender position \(d_t\) and attacker position \(p_t\), the defender-to-attacker vector is

\[
r_t = p_t-d_t, \qquad \hat{r}_t = \frac{r_t}{\lVert r_t\rVert}.
\]

If the smoothed defender velocity is \(v_{d,t}\), closing velocity is its dot-product projection onto that unit direction:

\[
c_{p,t}=v_{d,t}\cdot\hat{r}_t.
\]

Positive values indicate movement toward the attacker. The same calculation toward the ball gives \(c_{b,t}\), allowing the reaction heuristic to distinguish player-directed movement from a normal movement toward the ball.

Distance contributes through exponential decay:

\[
P_{d,t}=\exp\left(-\frac{\lVert r_t\rVert}{\sigma}\right).
\]

The auditable player-directed reaction coefficient \(R_{d,t}\in[0,1]\) blends positive closing velocity, recent distance reduction, player-versus-ball direction, recent ball engagement, zone entry, post-release following, possession and normalized defensive displacement. Each defender’s attention is conceptually:

\[
A_{d,t}=\operatorname{clip}\left(P_{d,t}(1+\alpha c^+_{p,t})R_{d,t}(1+\beta D_{d,t})\right),
\]

where \(D_{d,t}\) measures local and block-relative displacement, while velocity and displacement multipliers are bounded. Defensive-centroid velocity is calculated separately to reduce the chance that an ordinary whole-team shift is mistaken for player-specific pull.

Detected positions receive full reliability. Extrapolated positions receive a configurable weight (default `0.65`), combined across attacker, defender and ball observations. Frame-level Raw Gravity is the confidence-weighted sum over defenders:

\[
G^{raw}_t=\sum_d w_{d,t}A_{d,t}\ge 0.
\]

Expected Gravity is a non-negative contextual baseline using pitch location, distance to goal and touchline, on-ball state, ball proximity, local defensive density, attacking third or penalty-area location, transition, player speed, possession and defensive-block motion. Gravity Above Expectation is:

\[
G^{above}_t=G^{raw}_t-G^{expected}_t.
\]

Only eligible frames are aggregated. Adjacent qualifying frames separated by no more than a configurable gap are grouped into involvements, preventing every tenth of a second from being treated as an independent event. Each window records its duration, mean, peak, time-integrated area, on/off-ball state, reacting defenders, displacement and confidence.

## Data source

Phase 1 uses [SkillCorner Open Data](https://github.com/SkillCorner/opendata): broadcast-derived tracking for 10 Australian A-League matches from the 2024/25 season, sampled at 10 frames per second. Match metadata provides identities, teams and pitch dimensions; tracking frames provide player and ball positions, possession information and detected-versus-extrapolated status.

Raw tracking files are intentionally **not included** in this repository. The official fetch script downloads only the one public demo match into a git-ignored directory. SkillCorner’s licence and requested attribution are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The provider-specific JSON is isolated behind `SkillCornerAdapter`. The Gravity engine consumes a standardized internal representation, leaving room for future Metrica, licensed provider or video-derived adapters.

## System architecture

```mermaid
flowchart LR
    A[Tracking data] --> B[Provider adapter]
    B --> C[Coordinate normalization]
    C --> D[Motion estimation]
    D --> E[Eligibility filtering]
    E --> F[Spatial feature engineering]
    F --> G[Gravity calculation]
    G --> H[Involvement aggregation]
    H --> I[Validation and reporting]
```

The adapter preserves source reliability fields. Coordinate and motion layers normalize attacking direction, smooth velocity and acceleration, and filter implausible movement. The scoring layer remains provider-independent.

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/YOUR_USERNAME/football-gravity.git
cd football-gravity
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

## Reproducible demo

Download the single public demo match and run the official analysis:

```bash
./scripts/fetch_demo_data.sh
./scripts/run_demo.sh
```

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

This analyses G. May in match `2015213` and generates:

- `summary.json` — headline metrics and eligibility counts;
- `frame_metrics.csv` — interpretable frame-level features;
- `involvements.csv` — grouped attacking windows;
- `report.md` — readable match report;
- `demo_pitch_snapshot.png` — the highest-Gravity involvement;
- `demo_sequence.gif` — a short sequence around its peak;
- supporting diagnostic charts.

Generated outputs are git-ignored. Runtime depends on machine speed because the full match contains dense, per-defender tracking data. Remove `--compact-output` when the full per-defender `defender_attention.csv` audit table is required; it is intentionally omitted from the default demo because it can be hundreds of megabytes.

## Example outputs

### High-Gravity on-ball involvement

![High-Gravity on-ball example](docs/assets/high-gravity-on-ball.png)

Multiple defenders are committed around the ball carrier, producing Raw Gravity of `3.076` versus Expected Gravity of `0.926` in this reviewed frame.

### Relevant off-ball involvement

![Relevant off-ball example](docs/assets/relevant-off-ball.png)

The selected forward remains part of the attacking structure with two committed defenders despite being `18.2 m` from the ball.

### Low-Gravity eligible involvement

![Low-Gravity eligible example](docs/assets/low-gravity-eligible.png)

The frame is a valid attacking involvement, but no defender is classified as committed; Raw Gravity is correspondingly low.

### Excluded non-attacking frame

![Excluded non-attacking example](docs/assets/excluded-non-attacking.png)

The player’s team is not in possession, so Gravity is marked not applicable and does not lower the attacking average.

### Known false-positive risk: set play

![Known set-play false-positive example](docs/assets/known-false-positive-set-play.png)

Set plays and naturally crowded boxes can produce genuine high physical attention without proving player-specific causation. This reviewed example is retained as an explicit model risk rather than removed to improve rankings.

## Validation methodology

Validation deliberately tests behaviour rather than whether familiar attackers rank highly:

1. **Synthetic tactical scenarios** isolate no reaction, one closing defender, multiple collapsing defenders, crowding, counters, goalkeeper circulation, far-side pins and excluded defensive states.
2. **Automated assertions** test non-negativity, ordering, eligibility, confidence handling, movement geometry and provider adaptation.
3. **Complete-match visual review** samples high-, medium-, low- and excluded moments for two attackers and one midfielder from each team in match `2015213`.
4. **Multi-match calibration** includes only performances meeting configurable minutes, eligible-time, involvement-count and tracking-quality thresholds.
5. **Failure-mode diagnostics** test crowding, goal location, possession volume, sample size, set plays, extrapolation, block speed and involvement duration.
6. **Parameter sensitivity** varies proximity, closing, displacement, reaction, confidence, radius and eligibility parameters without changing the core model definition.

The test suite can be reproduced with:

```bash
python -m pytest -q
python run_synthetic_validation.py --output outputs/synthetic_validation
```

Aggregate validation artefacts are published in [`results/`](results/README.md). Raw frames and bulky audit trees are excluded.

## Results

- **10** professional matches analysed.
- **149** qualifying player-match performances from **108** unique players.
- **39** repository tests passed.
- **12** synthetic tactical scenarios produced **32** passing behavioural assertions.
- All seven tested parameter variants were marked stable; Spearman rank correlation ranged from `0.886` to `1.000` in the reviewed subset.
- Eligible minutes had little relationship with Gravity per involvement (`r = 0.049`), supporting the use of normalized metrics rather than total match volume.
- Low-confidence tracking represented only `0.32%` of sampled top-five-percent frames.
- Set plays represented `5.9%` of sampled eligible frames but `10.8%` of the highest five percent, confirming a meaningful false-positive risk.
- Natural crowding still has a material relationship with Raw Gravity (`r = 0.555`) and must be considered alongside Expected Gravity and visual evidence.
- Involvement duration strongly affects area under the curve (`r = 0.912`), so AUC should not be compared without duration diagnostics.

The published ranking combines sample-relative percentiles for Gravity per involvement, Gravity per eligible attacking minute, and on/off-ball involvement metrics. Categories such as “Elite within this sample” refer only to this small SkillCorner population. They are not claims about universal football ability.

## Known limitations

- Broadcast-derived tracking includes extrapolated and occasionally missing positions, especially for off-screen players.
- Player identification and possession labels are not perfect; confidence flags reduce but do not eliminate this uncertainty.
- The current Expected Gravity baseline is rule-based and shows systematic calibration limitations in the available sample.
- Natural crowding, penalty-area occupation and set plays can resemble player-caused defensive attraction.
- Stationary defender attachment and subtle off-ball pinning are harder to attribute than rapid closing movements.
- A broadcast sample of 10 matches is too small for league-independent percentiles or position-specific norms.
- Gravity is an observational association, not proof that the attacker causally produced every defensive movement.
- Match outcomes, tactical value and player quality cannot be inferred from Gravity alone.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use, bias, validation and interpretation guidance.

## Future work

- Train and cross-validate Expected Gravity on a larger multi-league comparison population.
- Add phase and set-piece controls derived from richer event labels.
- Establish position-, role- and competition-specific score bands with uncertainty intervals.
- Extend the provider-adapter interface to licensed tracking and a future Metrica adapter.
- Link defensive attraction to downstream space creation, progression and chance quality.
- Add video synchronization for faster expert review of candidate moments.

## Repository structure

```text
football-gravity/
├── run_analysis.py              # main command-line entry point
├── src/
│   ├── adapters/                # provider-independent adapter interface + SkillCorner
│   ├── gravity.py               # orchestration, eligibility and aggregation
│   ├── attention.py             # geometry and defender attention
│   ├── expected_attention.py    # contextual baseline
│   ├── involvements.py          # frame-to-window grouping
│   ├── velocity.py              # smoothed motion estimation and filtering
│   └── reporting.py             # machine- and human-readable outputs
├── tests/                       # unit, adapter and tactical behaviour tests
├── scripts/                     # demo data fetch and one-command reproduction
├── docs/assets/                 # five compressed, reviewed examples
├── results/                     # lightweight aggregate validation evidence
├── data/                        # catalogue, metadata and raw-data instructions
├── MODEL_CARD.md
└── THIRD_PARTY_NOTICES.md
```

## Full reproduction steps

1. Create the environment and install `requirements-dev.txt`.
2. Run `python -m pytest -q`.
3. Run the synthetic suite with `python run_synthetic_validation.py --output outputs/synthetic_validation`.
4. Run `./scripts/fetch_demo_data.sh` and `./scripts/run_demo.sh`.
5. Inspect `outputs/demo/report.md`, the peak pitch image and GIF before using the score analytically.

The full 10-match calibration requires a legal local copy of all SkillCorner Open Data matches. Point analysis tools at that local directory; do not commit raw tracking or generated frame-level outputs.

## Attribution

Football Gravity was created by Rudro Dutta and is released under the [MIT License](LICENSE).

Phase 1 uses [SkillCorner Open Data](https://github.com/SkillCorner/opendata). Credit: **SkillCorner — broadcast tracking data and associated open-data materials.** The upstream licence is reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This repository is an independent research project and is not affiliated with or endorsed by SkillCorner.

If you use or discuss this project, please cite the repository metadata in [CITATION.cff](CITATION.cff) and preserve the data-source attribution.
