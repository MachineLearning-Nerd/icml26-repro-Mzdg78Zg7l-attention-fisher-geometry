# Reconstruction and source-access notes

## Paper source

The primary source used for the paper record is the [ICML 2026 paper
page](https://icml.cc/virtual/2026/poster/64496), which exposes the title,
author, abstract, and OpenReview identifier `Mzdg78Zg7l`. The [OpenReview
record](https://openreview.net/forum?id=Mzdg78Zg7l) was linked from that page,
but its PDF returned an anti-bot challenge during this audit. No arXiv
identifier was available in the paper record or the repository metadata.

The ICML abstract supports the high-level C1/C2 statements and the
Bregman/Fisher framing. It also names additional results about a globally
shared quadratic metric, a multi-head local-curvature atlas, in-context
estimation, and ICE diagnostics. Those contributions are listed as
`NOT REPRODUCED` in the release because the current code does not implement
them.

## Implementation provenance

There is no official code repository, upstream commit, paper PDF, or external
dataset vendored in this repository. The files under `repro/src/` are a
clean-room implementation of standard exponential-family definitions,
softmax attention, Bayes normalization, log-linear constructions, and
one-dimensional Legendre/Bregman identities. The named background references
in source comments are context, not downloaded source dependencies.

The independent Bayes calculation in `exponential_family.py` uses the full
class-conditional log likelihood and normalizes it directly. The attention path
uses only `log(pi) + eta @ T(x) - A(eta)`, so the comparison tests the intended
class-independent base-measure cancellation.

## Scope interpretation

The repository's outputs are finite numerical certificates and negative
controls. They support the stated finite checks but do not turn floating-point
agreement into a proof of universal claims. Last-bit CSV changes across
dependency versions are expected; tolerances, row coverage, and boolean
verdicts are the release invariants.
