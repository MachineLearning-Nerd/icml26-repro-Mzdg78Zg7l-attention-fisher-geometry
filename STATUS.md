# STATUS — Attention Implements the Fisher Geometry of Exponential Families (`Mzdg78Zg7l`)

**Session:** NewPaper. **Last updated:** 2026-07-17. **State:** locally complete; GitHub push pending; HF queued.

## Source

- OpenReview `Mzdg78Zg7l` (Bodie Rubacher, Theory). No arxiv listing.
- **OpenReview PDF unreachable** (anti-bot challenge); clean-room reproduction
  from published claims + abstract using standard exponential-family theory.

## Evidence (locally complete)

- **C1 verified:** single attention head (logits = log prior + log likelihood)
  computes the exact Bayes posterior and posterior means. Across **7 exponential
  families**, worst |attention − Bayes| = **8.9e-16**; worst |value − E[μ|x]| =
  **1.3e-15**. Machine precision.
- **C2 verified:** single-head posteriors are precisely log-linear (iff). Head
  ⇒ log-linear residual **1.8e-15**; log-linear ⇒ head residual **1.1e-16**;
  quadratic-in-T posterior correctly rejected.
- **Fisher geometry support:** likelihood-as-Bregman identity to **1.8e-15**,
  Fisher metric ∇²A SPD, across 5 families.
- **26/26 pytest tests pass** (0.29 s).
- Trackio logbook complete, tagged, pinned, command-captured.

## Next

- Secret-scan → push public GitHub `MachineLearning-Nerd/icml26-repro-Mzdg78Zg7l-attention-fisher-geometry`.
- Publish `DineshAI/Mzdg78Zg7l` after HF quota reset; verify tags/bucket; `under_verdict`.
