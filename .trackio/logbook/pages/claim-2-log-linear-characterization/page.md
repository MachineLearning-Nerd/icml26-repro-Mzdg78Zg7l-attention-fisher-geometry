# Claim 2 — Log-linear characterization


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_9b81eac27169", "created_at": "2026-07-17T04:55:30+00:00", "title": "C2 verdict: single-head posteriors are precisely the log-linear class"}
-->
**Claim 2:** the posteriors representable by a single attention head are **precisely** the log-linear exponential-family class (iff).

- **(⇒)** Every single-head posterior is log-linear in T(x): the log-odds log(p(z|x)/p(z'|x)) = (b_z−b_{z'}) + ⟨key_z−key_{z'}, T(x)⟩ is **affine in T(x)**. Verified by fitting the log-odds vs T(x) across observations — residual **1.8e-15** for all 1-D-T families.
- **(⇐)** Every log-linear posterior exp(a_z + ⟨w_z, T(x)⟩)/Z is realised by a head with key_z=w_z, b_z=a_z. Verified exactly — residual **1.1e-16**.
- Combined with C1 (exponential-family Bayes posteriors *are* log-linear in T(x)), the representable set = **exactly** the log-linear class.

**Negative control:** a posterior that is *quadratic* in T(x) (curved log-odds) is **not** log-linear ⇒ **cannot** be represented by a single head. Detected (nonzero second difference of the log-odds). ✅

**Fisher-geometry support (the abstract's Bregman framing):** the likelihood-as-Bregman identity ⟨η_z,T⟩−A(η_z) = A*(T) − D_{A*}(T, μ_z) holds to **1.8e-15** across 5 families, with the Fisher metric G(η)=∇²A(η) positive-definite — i.e. attention's softmax is a softmax over Fisher/Bregman distances.
