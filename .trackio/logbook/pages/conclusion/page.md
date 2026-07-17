# Conclusion


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_e68404c34e28", "created_at": "2026-07-17T04:55:59+00:00", "title": "Executive summary", "pinned": true, "pinned_at": "2026-07-17T04:56:00+00:00"}
-->
**Both claims reproduced at full scale on CPU, verified to machine precision.**

A single softmax-attention head with query = sufficient statistic T(x), keys = natural parameters η_z, and biases = log π_z − A(η_z) computes the **exact Bayes posterior** and **posterior means** of an exponential-family mixture — verified against an *independently* normalized Bayes posterior to **8.9e-16** across **7 exponential families** (Bernoulli, Poisson, Exponential, Gaussian-known-σ², Gaussian-mean&var, Categorical). The representable class is **precisely log-linear** (iff, residual 1.8e-15; a quadratic-in-T posterior is correctly rejected). The likelihood-as-Bregman-divergence identity underlying the "Fisher geometry" framing holds to **1.8e-15** with positive-definite Fisher metric.

**Verdict:** C1 ✅ verified · C2 ✅ verified. 26/26 tests pass.

## Scope & cost
| | This reproduction | Full replication |
|---|---|---|
| Scope | Both claims, 7 exponential families incl. 2-D sufficient statistic | same |
| Hardware | 4 vCPU (CPU only) | any CPU |
| Time | <1 s (tests + evidence) | — |
| Cost | \$0 | — |
| Outcome | Both claims verified at machine precision | — |
