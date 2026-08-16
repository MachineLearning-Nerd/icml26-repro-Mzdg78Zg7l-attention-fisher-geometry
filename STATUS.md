# Status — icml26-attention-fisher-geometry

Last updated: 2026-08-16

Repository role: clean-room ICML 2026 reproduction and evidence audit for
*Attention Implements the Fisher Geometry of Exponential Families*.

## Current verdicts

| Evidence track | Result | Boundary |
| --- | --- | --- |
| C1 attention implements Bayes | **SUPPORTED — FINITE MACHINE-PRECISION CHECK** | 7 exponential-family configurations compare an independently normalized Bayes posterior and posterior means with errors below `1.4e-15` |
| C2 log-linear characterization | **SUPPORTED — FINITE ALGEBRAIC/NUMERICAL CHECK** | Five one-dimensional head⇒log-linear checks, one generic converse construction, and one quadratic negative control |
| Fisher/Bregman geometry | **SUPPORTING NUMERICAL EVIDENCE** | Five one-dimensional duality/identity checks and positive scalar Fisher curvature; not a separate scored claim |
| Quadratic shared metric, multi-head atlas, and head-count bounds | **NOT REPRODUCED** | No proof or multi-head approximation implementation |
| In-context estimation and ICE diagnostics | **NOT REPRODUCED** | No sequence-level training, stability, converse, or trained-model experiment |

## Paper and source status

- Primary record: [ICML 2026 paper page](https://icml.cc/virtual/2026/poster/64496).
- OpenReview: [Mzdg78Zg7l](https://openreview.net/forum?id=Mzdg78Zg7l).
- Author: Bodie Rubacher.
- No arXiv identifier is recorded for this paper. OpenReview's PDF was behind
  an anti-bot challenge during this audit.
- This repository has no official upstream code or pinned upstream commit. The
  implementation is clean-room and the source boundary is documented in
  [`docs/RECONSTRUCTION_NOTES.md`](docs/RECONSTRUCTION_NOTES.md).

## Evidence snapshot

- C1: 7/7 configurations verified; worst posterior error
  `8.881784197001252e-16`; worst posterior-mean error
  `1.3322676295501878e-15`.
- C2: maximum head⇒log-linear residual
  `1.7763568394002505e-15`; generic converse residual
  `1.1102230246251565e-16`; quadratic control rejected.
- Fisher/Bregman support: 5 families, worst error
  `1.7763568394002505e-15`, all recorded scalar Fisher curvatures positive.
- Focused suite: 26 tests pass on the committed snapshot.

## Known limitations

1. The finite numerical checks do not prove universal theorem statements.
2. The C2 head⇒log-linear path exercises only one-dimensional sufficient
   statistics; the generic converse is an algebraic construction, not a survey
   of all possible architectures.
3. `bregman.py` uses closed-form one-dimensional conjugates and finite
   differences for the Fisher metric; the multi-dimensional Gaussian and
   categorical cases are not counted in the Bregman support table.
4. No official implementation, paper PDF, raw paper data, trained model, or
   ICE diagnostic is included. Additional abstract-level contributions are
   explicitly `NOT REPRODUCED`.
5. Re-running the producer can change last-bit floating-point CSV values across
   dependency versions; release checks use tolerances and verdict fields.

## Publication state

The target public repository is
`MachineLearning-Nerd/icml26-attention-fisher-geometry`, with a single final
`main` branch and canonical MachineLearning-Nerd commit attribution. The
rename, original `master` state, and history normalization are recorded in
[`BRANCH_AUDIT.md`](BRANCH_AUDIT.md). The final GitHub state is accepted only
after [`verify_final.py`](verify_final.py) passes in a fresh clone.

The historical Trackio logbook remains under `.trackio/` for chronology; its
queued external Space is not scientific evidence for this release.
