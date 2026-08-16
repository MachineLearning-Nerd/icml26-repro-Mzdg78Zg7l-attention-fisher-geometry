---
title: "ICML 2026 Reproduction — Attention Implements the Fisher Geometry of Exponential Families"
emoji: "🔭"
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
tags:
  - icml2026-repro
  - attention
  - exponential-families
  - fisher-geometry
---

# icml26-attention-fisher-geometry

Independent ICML 2026 reproduction and evidence audit for [*Attention
Implements the Fisher Geometry of Exponential Families*](https://icml.cc/virtual/2026/poster/64496).

The paper's primary public record is the [ICML 2026 paper page](https://icml.cc/virtual/2026/poster/64496)
and its linked [OpenReview record](https://openreview.net/forum?id=Mzdg78Zg7l).
The author is Bodie Rubacher. At this audit date, the OpenReview PDF is behind
an anti-bot challenge and no arXiv identifier is recorded; this repository is
therefore a clean-room implementation from the published abstract/claim
description and standard exponential-family identities. It is not official
paper code and does not imply author endorsement.

## What the paper studies

The paper asks when softmax attention can implement Bayesian reasoning for a
finite latent class with exponential-family observations. Its abstract states
that one head can implement the Bayes posterior and posterior means exactly,
that single-head posteriors are precisely log-linear in the sufficient
statistic, and that the likelihood admits a negative-Bregman/Fisher-geometry
description. It also discusses a globally shared quadratic metric, a
multi-head local-curvature atlas, and in-context estimation results.

This repository counts only the finite checks listed below. The later
multi-head, in-context-estimation, and trained-ICE claims are explicitly
`NOT REPRODUCED` here.

## Evidence status

| Track | Result | What is actually checked |
| --- | --- | --- |
| C1 — attention implements Bayes | **SUPPORTED — FINITE MACHINE-PRECISION CHECK** | Independent direct Bayes normalization and a single attention head agree for 7 exponential-family configurations; posterior-mean values agree too |
| C2 — log-linear characterization | **SUPPORTED — FINITE ALGEBRAIC/NUMERICAL CHECK** | Head ⇒ log-linear is checked on 5 one-dimensional family instances; log-linear ⇒ head is checked generically; a quadratic posterior is rejected as a negative control |
| Fisher/Bregman geometry | **SUPPORTING NUMERICAL EVIDENCE** | Legendre duality, likelihood-as-Bregman identity, and positive finite-difference Fisher curvature are checked for 5 one-dimensional families; this is not a separate scored paper claim |
| Global shared quadratic metric iff dual potential is quadratic | **NOT REPRODUCED** | No proof checker or counterexample campaign is included |
| Multi-head local-curvature atlas and head-count bounds | **NOT REPRODUCED** | No multi-head approximation or head-count experiment is included |
| In-context plug-in consistency, stability, and converse | **NOT REPRODUCED** | No sequence-level estimation or excess-log-loss experiment is included |
| Controlled Gaussian/Bernoulli/Poisson ICE diagnostics | **NOT REPRODUCED** | No trained attention model or ICE diagnostic is included |

### Recorded finite results

- **C1:** all 7 configurations verify. The worst posterior error is
  `8.881784197001252e-16`; the worst posterior-mean error is
  `1.3322676295501878e-15`.
- **C2:** the largest head⇒log-linear residual is
  `1.7763568394002505e-15`; the generic log-linear⇒head residual is
  `1.1102230246251565e-16`; the quadratic non-log-linear control is rejected.
- **Fisher/Bregman support:** 5 one-dimensional families pass with worst
  recorded error `1.7763568394002505e-15` and positive scalar Fisher curvature.
- **Tests:** the focused suite contains 26 tests and passes on the committed
  evidence snapshot.

Machine-precision values are floating-point measurements, not formal proofs of
the paper's universal statements. Last-bit CSV values can vary with NumPy/SciPy
versions; the tolerances, verdict flags, and independent production paths are
the durable invariants.

## How each claim is produced

```text
ICML abstract/claim description + standard identities
  -> clean-room exponential-family implementations
  -> independent Bayes and attention calculations
  -> log-linear converse and quadratic negative control
  -> Bregman/Fisher support checks
  -> committed CSV/JSON evidence and release verifier
```

| Evidence | Producer | Persisted artifact |
| --- | --- | --- |
| C1 family definitions and attention construction | [`repro/src/exponential_family.py`](repro/src/exponential_family.py) — `ExponentialFamily`, `exact_bayes_posterior`, `attention_posterior`, `attention_value_output` | [`outputs/c1_attention_equals_bayes.csv`](outputs/c1_attention_equals_bayes.csv) and C1 section of [`outputs/summary.json`](outputs/summary.json) |
| C1 orchestration | [`repro/src/run_claims.py`](repro/src/run_claims.py) — `family_suite()` and `claim1()` | 7 rows covering Bernoulli, Poisson, Exponential, two known-variance Gaussian settings, Gaussian mean/variance, and Categorical |
| C2 head ⇒ log-linear | [`repro/src/loglinear.py`](repro/src/loglinear.py) — `is_loglinear_in_T()` | `head=>loglinear` rows in [`outputs/c2_loglinear_iff.csv`](outputs/c2_loglinear_iff.csv) |
| C2 log-linear ⇒ head | [`repro/src/loglinear.py`](repro/src/loglinear.py) — `loglinear_to_head()` and `run_claims.py::claim2()` | `loglinear=>head` row in `outputs/c2_loglinear_iff.csv` |
| C2 negative control | [`negative_nonloglinear_is_unrepresentable()`](repro/src/loglinear.py) | `negative(non-log-linear unrepresentable)` row in `outputs/c2_loglinear_iff.csv` |
| Fisher/Bregman support | [`repro/src/bregman.py`](repro/src/bregman.py) and `run_claims.py::fisher_geometry_support()` | [`outputs/fisher_geometry_support.csv`](outputs/fisher_geometry_support.csv) |
| Independent regression checks | [`repro/tests/test_attention_fisher.py`](repro/tests/test_attention_fisher.py) | 26 focused pytest tests |
| Release integrity | [`verify_final.py`](verify_final.py) | Required files, summary thresholds, branch policy, canonical identity, and focused tests |

## Reproduce

Use Python 3.11+ and the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q repro/tests/test_attention_fisher.py
python repro/src/run_claims.py
python verify_final.py
```

`run_claims.py` rewrites the three CSV files and `outputs/summary.json`. It is
safe to rerun, but floating-point last bits may differ across environments.
The suite uses no GPU, model download, external dataset, or official code.

## Repository layout

| Path | Purpose |
| --- | --- |
| `repro/src/exponential_family.py` | Six family classes plus the independent Bayes and attention calculations; C1 exercises seven configurations |
| `repro/src/loglinear.py` | C2 iff construction and quadratic negative control |
| `repro/src/bregman.py` | One-dimensional Legendre/Bregman identities and finite-difference Fisher support |
| `repro/src/run_claims.py` | Deterministic evidence producer |
| `repro/tests/` | Focused 26-test suite |
| `outputs/` | Committed CSV and JSON evidence |
| `docs/RECONSTRUCTION_NOTES.md` | Source-access and clean-room boundary |
| `CLAIM_EVIDENCE.md` | Paper-claim-to-code-to-artifact ledger |
| `SOURCE_MANIFEST.md` | Paper/source provenance, dependency and hash manifest |
| `BRANCH_AUDIT.md` | Original/final branch and history record |
| `CITATION.cff` | Citation metadata |
| `verify_final.py` | Fail-closed release verifier |

## Citation and thanks

Please cite the paper's ICML/OpenReview record and this independent audit when
reusing the implementation or evidence. See [`CITATION.cff`](CITATION.cff) and
[`SOURCE_MANIFEST.md`](SOURCE_MANIFEST.md).

Thank you to Bodie Rubacher for the clear connection between softmax
normalization, Bayes' rule, exponential-family duality, and Fisher geometry.
The published abstract and claim framing provide a useful clean-room target for
checking the exact finite identities while keeping the unreproduced parts of
the paper visible.
