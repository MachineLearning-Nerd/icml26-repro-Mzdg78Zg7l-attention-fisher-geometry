# Source, dependency, and evidence manifest

## Paper record

- Title: *Attention Implements the Fisher Geometry of Exponential Families*
- Author: Bodie Rubacher
- Venue: ICML 2026
- Primary paper page: [ICML 2026 poster 64496](https://icml.cc/virtual/2026/poster/64496)
- OpenReview record: [Mzdg78Zg7l](https://openreview.net/forum?id=Mzdg78Zg7l)
- arXiv: no identifier recorded in the available paper metadata
- Official code: no upstream code repository was identified for this release

The ICML page is the source for the title, author, abstract, and paper link.
OpenReview was checked as the linked record; its PDF was not machine-readable
during the audit because it returned an anti-bot challenge. The abstract-level
claims beyond C1/C2 are preserved in the claim ledger and marked
`NOT REPRODUCED` where this repository has no implementation.

## Clean-room implementation manifest

| Path | Role | Provenance |
| --- | --- | --- |
| `repro/src/exponential_family.py` | Bernoulli, Poisson, Exponential, Gaussian, and Categorical exponential-family definitions; direct Bayes and attention calculations | Standard exponential-family identities implemented independently |
| `repro/src/loglinear.py` | Head⇒log-linear, log-linear⇒head, and quadratic negative control | Algebraic construction from the published claim description |
| `repro/src/bregman.py` | One-dimensional Legendre conjugates, Bregman identity, and Fisher finite differences | Standard convex-duality identities; no upstream code copied |
| `repro/src/run_claims.py` | Deterministic producer for all committed CSV/JSON evidence | Local orchestrator |
| `repro/tests/test_attention_fisher.py` | 26 focused regression tests | Independent test paths |
| `docs/RECONSTRUCTION_NOTES.md` | Source-access and scope record | Audit notes |

There is no vendored paper PDF, official implementation, external dataset,
trained model, or pinned upstream commit. The historical `.trackio/` logbook is
retained as chronology and is not treated as independent scientific evidence.

## Dependencies and runtime

`requirements.txt` pins:

```text
numpy==2.3.1
scipy==1.15.3
pytest==8.4.1
```

The suite is CPU-only and completes in under a second on the original run. The
producer is deterministic in its inputs, but the last floating-point bit in
CSV error fields can vary across numerical library versions.

## Committed evidence snapshot

These hashes describe the output snapshot used for this release. A rerun may
change floating-point last bits while preserving the documented tolerances and
boolean verdicts.

| File | SHA-256 |
| --- | --- |
| `outputs/summary.json` | `92f14552df24747e83b7cf43ef0b1efc9f914584aa1900de4a7eaad6d5f54d5a` |
| `outputs/c1_attention_equals_bayes.csv` | `02a5c3342960efd0340df3de4a5431a295db99a2389b939d688546e031b3818d` |
| `outputs/c2_loglinear_iff.csv` | `4df7fa32430bbedc9dec8999d227ae7c172b95c0ec3305db500170beeb15bcbd` |
| `outputs/fisher_geometry_support.csv` | `e4c74d6718dbff950eed81c0fbe0f1a7082304a6f7edb27abe3a97bf6b8b9fbe` |

## Citation

When reusing the scientific method or claims, cite the paper:

```bibtex
@inproceedings{rubacher2026attention,
  title     = {Attention Implements the Fisher Geometry of Exponential Families},
  author    = {Rubacher, Bodie},
  booktitle = {Proceedings of the International Conference on Machine Learning},
  year      = {2026},
  url       = {https://icml.cc/virtual/2026/poster/64496}
}
```

When reusing this clean-room audit, also cite [`CITATION.cff`](CITATION.cff)
and identify that its finite checks are not a full reproduction of the
multi-head, in-context, or ICE contributions.

## Thank you

Thank you to Bodie Rubacher for the concise formulation linking Bayesian
normalization, exponential-family sufficient statistics, softmax attention,
and Fisher/Bregman geometry. The public abstract makes a useful target for an
independent finite audit while leaving the unreproduced claims clearly scoped.
