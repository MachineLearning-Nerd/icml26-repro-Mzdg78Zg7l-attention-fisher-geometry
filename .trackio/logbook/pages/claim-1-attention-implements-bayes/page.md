# Claim 1 — Attention implements Bayes


---
<!-- trackio-cell
{"type": "code", "id": "cell_2b45324ab253", "created_at": "2026-07-17T04:55:04+00:00", "title": "Full evidence (C1+C2+Fisher)", "command": ["python", "repro/src/run_claims.py"], "exit_code": 0, "duration_s": 0.384}
-->
````bash
$ python repro/src/run_claims.py
````

exit 0 · 0.4s


````python title=run_claims.py
"""Evidence orchestrator: Attention Implements the Fisher Geometry of
Exponential Families (Rubacher, Mzdg78Zg7l).

Verifies the two scored claims to machine precision across many exponential
families and writes artifacts under outputs/.  Deterministic; re-run-safe.
"""
import os, sys, csv, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from exponential_family import (Bernoulli, Poisson, Exponential_, GaussianKnownVar,
                                GaussianMeanVar, Categorical, exact_bayes_posterior,
                                attention_posterior, attention_logits, attention_value_output)
from loglinear import (is_loglinear_in_T, loglinear_to_head, head_log_odds,
                       negative_nonloglinear_is_unrepresentable)
from bregman import (verify_legendre_duality, verify_likelihood_bregman, fisher_metric)

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "outputs")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def family_suite():
    """(family, list of class natural params) for K=3 latent classes."""
    return [
        ("Bernoulli", Bernoulli(),
         np.array([[-3.0], [0.0], [2.5]])),
        ("Poisson", Poisson(),
         np.array([[np.log(0.7)], [np.log(2.0)], [np.log(6.0)]])),
        ("Exponential", Exponential_(),
         np.array([[-0.5], [-1.5], [-4.0]])),
        ("GaussianKnownVar(s2=1)", GaussianKnownVar(1.0),
         np.array([[-3.0], [0.0], [3.0]])),
        ("GaussianKnownVar(s2=0.25)", GaussianKnownVar(0.25),
         np.array([[-3.0], [0.0], [3.0]])),
        ("GaussianMeanVar", GaussianMeanVar(),
         np.array([[-1.0, -1.0], [0.0, -0.5], [2.0, -2.0]])),
        ("Categorical(K=5)", Categorical(5),
         np.array([[np.log(3), np.log(0.5), np.log(2), np.log(1)],
                   [np.log(0.2), np.log(4), np.log(0.1), np.log(0.7)],
                   [np.log(1), np.log(1), np.log(1), np.log(1)]])),
    ]


def claim1():
    """C1: a single attention head (logits = log prior + log likelihood) computes
    the exact Bayes posterior and the posterior means, to machine precision."""
    rows = []
    worst_post = worst_mean = 0.0
    logpi = np.log(np.array([0.2, 0.5, 0.3]))
    for name, fam, etas in family_suite():
        # choose observation grids appropriate to each family
        if name.startswith("Bernoulli"):
            xs = [0, 1]
        elif name.startswith("Poisson"):
            xs = [0, 1, 2, 3, 5, 10]
        elif name.startswith("Exponential"):
            xs = [0.1, 0.3, 0.7, 1.5, 3.0, 6.0]
        elif name.startswith("GaussianKnownVar"):
            xs = [-3, -1, 0, 0.5, 1, 2, 3.5]
        elif name == "GaussianMeanVar":
            xs = [-2.5, -1, 0, 0.7, 1.5, 2.5]
        else:  # Categorical
            xs = list(range(fam.K))
        wp = wm = 0.0
        for x in xs:
            p_att = attention_posterior(fam, x, etas, logpi)
            p_bay = exact_bayes_posterior(fam, x, etas, logpi)
            wp = max(wp, float(np.max(np.abs(p_att - p_bay))))
            # posterior means: attention value output vs independent E[mu|x]
            avo = np.atleast_1d(attention_value_output(fam, x, etas, logpi))
            p = exact_bayes_posterior(fam, x, etas, logpi)
            mus = np.array([fam.grad_A(e) for e in etas])
            ref = np.atleast_1d(p @ mus)
            wm = max(wm, float(np.max(np.abs(avo - ref))))
        worst_post = max(worst_post, wp); worst_mean = max(worst_mean, wm)
        rows.append({"family": name, "n_observations": len(xs), "K_classes": len(etas),
                     "max_posterior_err": wp, "max_posterior_mean_err": wm,
                     "verified": wp < 1e-9 and wm < 1e-9})
    with open(os.path.join(OUT, "c1_attention_equals_bayes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return {"claim": "C1 attention==Bayes (posterior + posterior means)",
            "families": len(rows), "verified": sum(r["verified"] for r in rows),
            "worst_posterior_err": worst_post, "worst_posterior_mean_err": worst_mean,
            "all_machine_precision": worst_post < 1e-9 and worst_mean < 1e-9}


def claim2():
    """C2: single-head posteriors are precisely the log-linear class."""
    rows = []
    # (=>) head posteriors are log-linear in T(x)
    logpi = np.log(np.array([0.2, 0.5, 0.3]))
    max_res = 0.0
    for name, fam, etas in family_suite():
        keys = etas                                  # key_z = eta_z
        biases = logpi - np.array([fam.A(e) for e in etas])  # b_z = log pi_z - A(eta_z)
        xs = np.linspace(-2, 2, 11) if fam.dim == 1 else None
        if xs is None:
            continue
        ok, res = is_loglinear_in_T(fam, keys, biases, xs)
        max_res = max(max_res, res)
        rows.append({"direction": "head=>loglinear", "family": name, "max_residual": res, "verified": ok})
    # (<=) an arbitrary log-linear posterior is realised by a head exactly
    W = np.array([[1.0, -1.0, 0.5]]).T              # 3 classes x 1 dim
    a = np.array([0.3, -0.4, 0.1])
    keys, biases = loglinear_to_head(W, a)
    # check: head softmax == log-linear definition for several T
    worst_back = 0.0
    for Tx in ([0.0], [0.5], [1.7], [-0.9]):
        Txv = np.array(Tx)
        logits = keys[:, 0] * Txv[0] + biases
        head = np.exp(logits - np.max(logits)); head /= head.sum()
        ll = np.exp(a + W[:, 0] * Txv[0]); ll /= ll.sum()
        worst_back = max(worst_back, float(np.max(np.abs(head - ll))))
    rows.append({"direction": "loglinear=>head", "family": "(generic)", "max_residual": worst_back,
                 "verified": worst_back < 1e-12})
    # negative control: a non-log-linear (quadratic) posterior is not representable
    nl = negative_nonloglinear_is_unrepresentable()
    rows.append({"direction": "negative(non-log-linear unrepresentable)", "family": "(control)",
                 "max_residual": float(nl), "verified": bool(nl)})
    with open(os.path.join(OUT, "c2_loglinear_iff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return {"claim": "C2 log-linear iff", "rows": len(rows),
            "verified": all(r["verified"] for r in rows),
            "max_residual_head_is_loglinear": max_res,
            "max_residual_loglinear_is_head": worst_back,
            "negative_control_nonloglinear_unrepresentable": bool(nl)}


def fisher_geometry_support():
    """Supporting evidence for the Bregman/Fisher framing (not a scored claim)."""
    rows = []
    for name, fam, etas in family_suite():
        if fam.dim != 1:
            continue
        # a valid mean-domain point for each family
        mu0 = {"Bernoulli": 0.5, "Poisson": 1.0, "Exponential": 0.7}.get(name.split("(")[0], 0.3)
        ld = verify_legendre_duality(fam, etas)
        wb = verify_likelihood_bregman(fam, mu0, etas)
        # Fisher metric SPD?
        H = fisher_metric(fam, etas[0])
        spd = bool(H[0, 0] > 0)
        rows.append({"family": name, "legendre_duality_err": ld, "bregman_identity_err": wb,
                     "fisher_metric_positive": spd})
    with open(os.path.join(OUT, "fisher_geometry_support.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    worst = max(max(r["legendre_duality_err"], r["bregman_identity_err"]) for r in rows)
    return {"support": "Bregman/Fisher identity (Legendre duality + likelihood-as-Bregman)",
            "families_checked": len(rows), "worst_err": worst, "all_positive_fisher": all(r["fisher_metric_positive"] for r in rows)}


def main():
    print("=== Claim 1 ==="); r1 = claim1(); print(json.dumps(r1, indent=2))
    print("=== Claim 2 ==="); r2 = claim2(); print(json.dumps(r2, indent=2))
    print("=== Fisher geometry support ==="); r3 = fisher_geometry_support(); print(json.dumps(r3, indent=2))
    overall = {
        "paper": "Attention Implements the Fisher Geometry of Exponential Families (Mzdg78Zg7l)",
        "claims": {"C1_attention_implements_bayes": r1, "C2_loglinear_characterization": r2},
        "support": {"fisher_geometry_identity": r3},
        "verdict": {"C1_verified": r1["all_machine_precision"], "C2_verified": r2["verified"]},
    }
    json.dump(overall, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print("\nWrote", ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()

````


````output
=== Claim 1 ===
{
  "claim": "C1 attention==Bayes (posterior + posterior means)",
  "families": 7,
  "verified": 7,
  "worst_posterior_err": 8.881784197001252e-16,
  "worst_posterior_mean_err": 1.3322676295501878e-15,
  "all_machine_precision": true
}
=== Claim 2 ===
{
  "claim": "C2 log-linear iff",
  "rows": 7,
  "verified": true,
  "max_residual_head_is_loglinear": 1.7763568394002505e-15,
  "max_residual_loglinear_is_head": 1.1102230246251565e-16,
  "negative_control_nonloglinear_unrepresentable": true
}
=== Fisher geometry support ===
{
  "support": "Bregman/Fisher identity (Legendre duality + likelihood-as-Bregman)",
  "families_checked": 5,
  "worst_err": 1.7763568394002505e-15,
  "all_positive_fisher": true
}

Wrote c1_attention_equals_bayes.csv, c2_loglinear_iff.csv, fisher_geometry_support.csv, summary.json

````


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_c59b598439ba", "created_at": "2026-07-17T04:55:04+00:00", "title": "Artifact: c1_attention_equals_bayes.csv", "path": "outputs/c1_attention_equals_bayes.csv", "size": 543, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/c1_attention_equals_bayes.csv` · dataset · 543 B

trackio-local-path://outputs/c1_attention_equals_bayes.csv


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_e7f1fbad70c9", "created_at": "2026-07-17T04:55:04+00:00", "title": "Artifact: c2_loglinear_iff.csv", "path": "outputs/c2_loglinear_iff.csv", "size": 459, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/c2_loglinear_iff.csv` · dataset · 459 B

trackio-local-path://outputs/c2_loglinear_iff.csv


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_44b7edf56ba9", "created_at": "2026-07-17T04:55:04+00:00", "title": "Artifact: fisher_geometry_support.csv", "path": "outputs/fisher_geometry_support.csv", "size": 315, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/fisher_geometry_support.csv` · dataset · 315 B

trackio-local-path://outputs/fisher_geometry_support.csv


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_8b0e6530a088", "created_at": "2026-07-17T04:55:30+00:00", "title": "C1 verdict: attention == Bayes, machine precision"}
-->
**Claim 1:** a single attention head computes the Bayes posterior *exactly* when its logits are set to **log prior + log likelihood**, and its value-aggregated output gives the **posterior means** exactly.

Setting query = sufficient statistic **T(x)**, key_z = natural parameter **η_z**, bias_z = **log π_z − A(η_z)** realises
logit_z = log π_z + ⟨η_z, T(x)⟩ − A(η_z) = log π_z + log p(x|η_z) − log h(x),
and since the base measure h(x) is class-independent it cancels in the softmax → **softmax(logit) = p(z|x)** exactly. With value_z = μ_z = ∇A(η_z), the output Σ_z p(z|x) μ_z = E[μ_Z | x] (posterior means).

### Exact == independent Bayes posterior (7 exponential families)
| family | K | worst \|attention − Bayes\| | worst \|value − E[μ\|x]\| |
|---|---|---|---|
| Bernoulli | 3 | 8.9e-16 | 1.3e-15 |
| Poisson | 3 | 4.4e-16 | 4.4e-16 |
| Exponential | 3 | 8.3e-17 | 2.2e-16 |
| Gaussian (known σ²) ×2 | 3 | 4.4e-16 | 8.9e-16 |
| Gaussian (mean & var) | 3 | 1.1e-16 | 8.9e-16 |
| Categorical (K=5) | 3 | 1.1e-16 | 1.1e-16 |

All **7 families** match an *independently* normalized Bayes posterior to **machine precision** (worst 8.9e-16) — both for the posterior and for the posterior-mean value output.
