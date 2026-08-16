# Claim-to-evidence map

This ledger separates what the paper says from what this clean-room repository
actually checks. `SUPPORTED` means supported within the finite protocol written
here; it does not mean that a floating-point experiment proves a universal
theorem.

## Scope table

| Paper/result area | Release label | Producer and evidence | Boundary |
| --- | --- | --- | --- |
| C1 — one head implements Bayes posterior and posterior means | `SUPPORTED_FINITE_MACHINE_PRECISION` | `run_claims.py::claim1()` compares `exact_bayes_posterior()` with `attention_posterior()` and `attention_value_output()` across 7 configurations; raw rows in `outputs/c1_attention_equals_bayes.csv` | Finite grids and floating-point tolerances only |
| C2 — single-head posteriors are log-linear | `SUPPORTED_FINITE_ALGEBRAIC_NUMERICAL` | `loglinear.py::is_loglinear_in_T()` checks head⇒log-linear for 5 one-dimensional families; `loglinear_to_head()` checks the converse; `negative_nonloglinear_is_unrepresentable()` is the control | The checks instantiate the algebraic characterization; they are not a formal proof checker for every architecture |
| Negative control — quadratic posterior | `VERIFIED_NEGATIVE_CONTROL` | Nonzero second finite difference of a quadratic log-odds is recorded in `outputs/c2_loglinear_iff.csv` | One explicit control construction |
| Negative-Bregman/Fisher framing | `SUPPORTING_NUMERICAL_EVIDENCE` | `bregman.py` checks closed-form one-dimensional conjugates, likelihood-as-Bregman identity, and finite-difference Fisher curvature for 5 families | Supporting identity only; multi-dimensional Bregman geometry is not counted |
| Shared quadratic metric theorem | `NOT_REPRODUCED` | No proof audit or counterexample campaign | No claim made |
| Multi-head local-curvature atlas and head-count bounds | `NOT_REPRODUCED` | No multi-head implementation or approximation sweep | No claim made |
| In-context estimation results | `NOT_REPRODUCED` | No plug-in consistency, finite-sample stability, converse, or sequence-level experiment | No claim made |
| ICE diagnostics | `NOT_REPRODUCED` | No trained attention model or Gaussian/Bernoulli/Poisson ICE run | No claim made |

## C1 production path

`repro/src/run_claims.py::family_suite()` defines seven configurations:

- Bernoulli;
- Poisson;
- Exponential;
- Gaussian with known variance `1`;
- Gaussian with known variance `0.25`;
- Gaussian with unknown mean and variance, using the two-dimensional statistic
  `(x, x²)`; and
- Categorical with five outcomes.

For each configuration, `claim1()` uses a fixed three-class prior and an
observation grid. The reference path calls
`exact_bayes_posterior()`, which directly computes class-conditional log
likelihoods and normalizes them. The attention path calls
`attention_posterior()`, whose logits are

```text
log(pi_z) + <eta_z, T(x)> - A(eta_z)
```

The value path uses `grad_A(eta_z)` as values and compares the weighted output
with the independently computed posterior mean. The producer writes one row
per configuration and aggregates the maximum errors in `outputs/summary.json`.

The committed result is 7/7 verified, with worst posterior error
`8.881784197001252e-16` and worst posterior-mean error
`1.3322676295501878e-15`.

## C2 production path

`repro/src/loglinear.py` contains both directions of the finite construction:

1. `is_loglinear_in_T()` computes head log-odds and checks the affine form in
   `T(x)` for Bernoulli, Poisson, Exponential, and two known-variance Gaussian
   configurations. The Gaussian mean/variance and Categorical configurations
   are not included in this one-dimensional log-odds table.
2. `loglinear_to_head()` directly maps arbitrary weights and intercepts to keys
   and biases, then `run_claims.py::claim2()` compares the resulting softmax to
   the target log-linear posterior.
3. `negative_nonloglinear_is_unrepresentable()` creates a two-class quadratic
   log-odds control and checks that its second finite difference is nonzero.

The recorded head⇒log-linear residual is at most
`1.7763568394002505e-15`; the generic converse residual is
`1.1102230246251565e-16`; and the negative control is true.

## Fisher/Bregman supporting path

`repro/src/bregman.py` provides closed-form convex conjugates for the
one-dimensional families, checks `A*(mu)+A(eta)=<eta,mu>`, compares the
likelihood-as-Bregman identity, and estimates `nabla²A(eta)` by finite
differences. `run_claims.py::fisher_geometry_support()` records five rows and
requires positive scalar curvature. This supports the geometric interpretation
used by the abstract; it does not reproduce the paper's shared-metric theorem.

## Test path and reproducibility boundary

[`repro/tests/test_attention_fisher.py`](repro/tests/test_attention_fisher.py)
repeats C1, C2, the quadratic control, duality, Bregman identity, and a Fisher
positive-curvature check in 26 tests. The producer and tests use no GPU,
network data, trained checkpoint, official source, or paper-specific dataset.
The additional paper-level contributions listed as `NOT REPRODUCED` remain
outside the evidence release.
