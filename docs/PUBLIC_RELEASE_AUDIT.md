# Football Gravity public-release audit

Audit date: 22 July 2026

Candidate repository: `https://github.com/rudrodutta11-hash/gravity`

Scope: release candidate audited locally before publication and subsequently
merged into the public `main` branch through PR #1.

## Files and surfaces inspected

- all source modules under `src/`, root analysis and validation entry points,
  adapters, reporting, visualization, and configuration;
- all tests and the `pyproject.toml` pytest configuration;
- `README.md`, `MODEL_CARD.md`, the project memo, contribution guide,
  citation metadata, license, and third-party notice;
- demo scripts, dependency files, and `.github/workflows/tests.yml`;
- public aggregate calibration results, predictive-value summaries, and the
  separate teammate-space summaries;
- local generated reports, ignored validation trees, environment directories,
  and candidate tracked-file inventory.

## Corrections made

- Replaced the stale placeholder clone target with
  `https://github.com/rudrodutta11-hash/gravity.git` and the correct `cd gravity`
  instruction.
- Replaced stale 39- and 57-test statements with the executed final count of 66:
  18 predictive-specific, 9 teammate-space-specific, and 39 other checks.
- Restructured the README opening for fast recruiter review and added a clear
  demonstrated-versus-in-development status section.
- Clarified the distinction between defensive attention, contextual expectation,
  downstream attacking conversion, and teammate-space geometry.
- Updated the model card and project memo to present Raw Gravity as the headline
  defensive-attention measure and downstream conversion as a separate research
  layer.
- Removed a duplicate project memo.
- Published compact predictive-value and teammate-space result summaries with
  sample sizes, model specifications, uncertainty, FDR results, open-play
  estimates, leave-one-match-out robustness, and development scope.
- Added repository URLs to `CITATION.cff` and added a defensible resume-claims
  guide.
- Expanded `.gitignore` to exclude alternate virtual-environment names while
  retaining raw data, generated outputs, and local validation trees outside the
  release.
- Fixed `scripts/fetch_demo_data.sh`: GitHub's raw URL returned a 134-byte Git
  LFS pointer, so the script now uses GitHub's media endpoint and rejects LFS
  pointers or implausibly small tracking downloads.
- Confirmed no diff in the core Gravity, attention, configuration,
  displacement, eligibility, or involvement modules. Predictive-diagnostic
  changes add leakage and robustness controls without altering the signal.

## Authorship

Authorship is resolved as **Rudro Dutta**. The GitHub owner is
`rudrodutta11-hash`; local Git author and committer metadata use
`rudrodutta11-hash <rudrodutta11@gmail.com>`; the repository license,
`CITATION.cff`, package metadata, README, and public documents consistently use
Rudro Dutta. No competing public author name remains.

## Reproduction checks

The candidate file manifest was copied into an isolated 1.1 MB checkout with no
Git metadata, raw tracking, generated outputs, or local environment. A new
Python 3.12.1 virtual environment was created and dependencies were installed
from `requirements-dev.txt`.

| Check | Result |
|---|---|
| Dependency installation | Passed in a fresh environment |
| Complete test suite | **66 passed in 33.64 seconds** in the final isolated candidate; the first fresh-environment pass also succeeded |
| Static compilation | Passed: `python -m compileall -q src` |
| Shell syntax | Passed for both demo scripts |
| Demo-data fetch | Passed after the Git LFS URL correction |
| Official demo | Passed for match `2015213`, player `38673` |
| Demo outputs | Summary JSON, frame/involvement CSVs, Markdown report, pitch snapshot, short GIF, and seven plots produced |
| Markdown relative links | 16 public Markdown files checked; 0 missing relative targets |
| Configured lint/formatter | None configured; no lint result claimed |

The demo reported 7,771 eligible/valid frames, 139 involvements, average Raw
Gravity `0.4444`, and peak Raw Gravity `3.0762`. These values are reproduction
evidence, not a player-quality claim.

## Continuous integration

The approved `resume-readiness-audit` head was squash-merged through PR #1 as
commit `1c2ae4b4f45000e9bedda5669954859abb6ee456`. The post-merge
`.github/workflows/tests.yml` run completed successfully. Both matrix jobs—
`test (3.10)` and `test (3.12)`—installed `requirements-dev.txt`, compiled
`src`, and passed the complete 66-test automated suite. A linked badge for the
real `tests.yml` workflow is published in `README.md` against the default
`main` branch.

## Licensing and data handling

- Project code is MIT licensed and attributed to Rudro Dutta.
- SkillCorner attribution and upstream MIT terms remain prominent in
  `THIRD_PARTY_NOTICES.md`.
- No raw tracking JSONL, match video, large frame table, private audit tree, API
  key, token, password, private key, or local environment is in the candidate
  file manifest.
- The five public match-derived images are lightweight analytical pitch
  visualizations, not copyrighted broadcast frames.
- The official fetch and demo outputs are written only to git-ignored `data/`
  and `outputs/` paths.
- Secret-pattern scanning found only protective `.gitignore` entries for
  `*.pem` and `*.key`; no secret value was found.

## Public results and claims

The forward-outcome diagnostic established a clear construct boundary:
Football Gravity measures defensive burden and resource concentration, while
the subsequent conversion of that attention belongs in a separate analytical
layer. Coefficient-level findings and robustness checks remain available in the
dedicated technical report.

The separate observational teammate-space diagnostic is published as
`provisional_support`. Independent nearest-defender and local-density outcomes
receive the greatest evidential weight; broader space-quality measurement and
expert-labelled attribution remain in development.

Presentation and interview wording is documented in
[`RESUME_CLAIMS.md`](RESUME_CLAIMS.md).

## Intentionally not published

- raw SkillCorner tracking and match metadata;
- the 47,439-row predictive outcome table;
- teammate-level and defender-link row tables;
- full local multi-match audit trees and 85 generated space-study images;
- caches, virtual environments, temporary downloads, and demo outputs.

## Current development scope

- Full 10-match reproduction requires a lawful local copy of the upstream data
  and the documented calibration inputs; only the one-match public demo is
  automated.
- Expected Gravity remains an experimental secondary baseline while held-out
  calibration is developed.
- The comparison population currently covers 10 matches from one competition;
  multi-league, cross-provider, and expert-labelled validation are planned.

## Final classification

**`resume_ready`**

The repository is locally reproducible, concise, attribution-consistent, and
clear about the distinction between validated defensive-attention measurement
and extensions still in development. Local and public CI verification pass,
and no repository release blocker remains.
