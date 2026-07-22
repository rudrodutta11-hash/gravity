# Teammate-space diagnostic: test and integrity summary

## Construction

Teammate geometry is measured from one second before the Gravity peak to the
peak and one second after it. A contributing defender's prior responsibility
is assessed 0.5 seconds before the peak. Subsequent exploitation is kept
separate and checked through three seconds after the peak.

Defenders are linked to the nearest prior teammate when within 12 m; otherwise
the responsibility is labelled as a zone. When the same defender/affected-
teammate pair is attributed to multiple selected attackers at the same peak,
credit is divided by the number of overlapping attributions and documented.

## Statistical controls

Controlled models include role, player and ball location, on/off-ball state,
transition, team possession share, local density, set play, match-team, data
confidence, duration, stationary marking, and rapid closing. Intervals use
possession-cluster-robust standard errors. Five primary outcomes form one
Benjamini–Hochberg family. Open-play models and ten leave-one-match-out refits
are reported.

Matched comparisons remain within the same match, team, on/off-ball state,
transition state, and set-play state, then use nearest-neighbour matching on
location, density, confidence, duration, possession share, and role.

## Failure-mode audit

- 1,641 high-Gravity/no-measurable-space audit cases;
- 1,239 low-Gravity/measurable-space audit cases;
- 2,704 stationary-marking involvements, including 1,687 off-ball;
- 1,072 far-side-pin candidates;
- 85 locally generated audit images across supportive and contradictory cases.

The binary attributed criterion and defender-reallocation proxy partly reuse
Gravity contributor identification. They are not fully independent validation
targets. The independent nearest-defender and density outcomes have greater
evidential value; the density effect was statistically detectable but small in
magnitude. Passing-lane openness failed to support the hypothesis.

## Tests

Nine teammate-space-specific tests cover lane geometry, directional movement,
reallocation ordering, persistence, overlap attribution, known-positive and
known-null recovery, within-context matching, and conservative evidence
classification. The final local repository audit records 66 passing tests.
