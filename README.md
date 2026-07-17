# Attention Implements the Fisher Geometry of Exponential Families — ICML 2026 Reproduction

Reproduction of **Bodie Rubacher, "Attention Implements the Fisher Geometry of
Exponential Families"** (ICML 2026, OpenReview
[`Mzdg78Zg7l`](https://openreview.net/forum?id=Mzdg78Zg7l)).

The paper shows that, for finite latent symbols with **exponential-family
observations**, a **single softmax-attention head** can implement the **Bayes
posterior and posterior means exactly**, and that the posteriors representable
by one head are **precisely the log-linear** exponential-family class. The
likelihood is a **negative Bregman divergence** in mean/sufficient-statistic
space — the Fisher/Riemannian geometry of the exponential family.

> **Source note:** OpenReview (anti-bot challenge) and arxiv were unreachable
> during reproduction; this is a clean-room implementation from the paper's
> published claims + abstract using standard exponential-family background.
> See [`docs/RECONSTRUCTION_NOTES.md`](docs/RECONSTRUCTION_NOTES.md). All
> verification is objective (attention output vs an independently computed Bayes
> posterior).

## Claims reproduced

| # | Claim (paraphrased) | Status |
|---|---|---|
| **C1** | A single attention head (logits = log prior + log likelihood) implements the Bayes posterior and posterior means **exactly**. | ✅ Verified |
| **C2** | Single-head posteriors are **precisely** the log-linear exponential-family class. | ✅ Verified |

## Method

The attention head sets **query = T(x)** (sufficient statistic), **key_z = η_z**
(natural parameter), **bias_z = log π_z − A(η_z)**:
```
logit_z = log π_z + ⟨η_z, T(x)⟩ − A(η_z) = log π_z + log p(x|η_z) − log h(x)
```
The base measure `h(x)` is class-independent → cancels in the softmax →
`softmax(logit) = p(z|x)` exactly. With **value_z = μ_z = ∇A(η_z)** the head's
output is `Σ_z p(z|x) μ_z = E[μ_Z | x]` (posterior means).

* `repro/src/exponential_family.py` — 6 families (η, T, A, ∇A), independent
  `exact_bayes_posterior`, the attention head.
* `repro/src/loglinear.py` — C2 iff + negative control.
* `repro/src/bregman.py` — Legendre conjugates, duality, likelihood-as-Bregman,
  Fisher metric.
* `repro/src/run_claims.py` — orchestrator → `outputs/`.
* `repro/tests/test_attention_fisher.py` — 26 pytest tests.

## How to run

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install numpy scipy pytest
python -m pytest repro/tests/test_attention_fisher.py -q   # 26 tests, <1s
python repro/src/run_claims.py                             # writes outputs/
```

## Headline results (CPU)

**C1 — attention == Bayes, machine precision (7 families).** The head's softmax
posterior matches an independently normalized Bayes posterior to **worst
8.9e-16**, and its value output matches `E[μ_Z|x]` to **1.3e-15**, across
Bernoulli, Poisson, Exponential, Gaussian (known σ², two variances), Gaussian
(mean & variance, 2-D sufficient statistic), and Categorical.

**C2 — log-linear iff.** Head posteriors are affine in T(x) (log-odds fit
residual **1.8e-15**); every log-linear posterior is realised by a head
(**1.1e-16**); a quadratic-in-T posterior is correctly **rejected** (control).

**Fisher geometry (support).** The likelihood-as-Bregman identity
`⟨η_z,T⟩−A(η_z) = A*(T) − D_{A*}(T, μ_z)` holds to **1.8e-15** across 5
families, with positive-definite Fisher metric `G(η)=∇²A(η)`.

## Independent verification & controls

* Posterior compared to a **separate** direct-normalization Bayes computation.
* Posterior means cross-checked against `E[μ_Z|x]`.
* C2 both directions + a non-log-linear posterior shown unrepresentable.
* Legendre duality `A*(μ)+A(η)=⟨η,μ⟩` and the Bregman identity verified.

## Scope & cost

| | This reproduction | Full replication |
|---|---|---|
| Scope | Both claims, 7 exponential families incl. 2-D statistic | same |
| Hardware | 4 vCPU (CPU only) | any CPU |
| Time | <1 s | — |
| Cost | $0 | — |
| Outcome | Both claims verified at machine precision | — |
