"""Formal pytest suite: Attention Implements the Fisher Geometry of Exponential
Families (Rubacher, Mzdg78Zg7l).  Run: pytest -q repro/tests"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pytest
from exponential_family import (Bernoulli, Poisson, Exponential_, GaussianKnownVar,
                                GaussianMeanVar, Categorical, exact_bayes_posterior,
                                attention_posterior, attention_logits, attention_value_output)
from loglinear import (is_loglinear_in_T, loglinear_to_head,
                       negative_nonloglinear_is_unrepresentable)
from bregman import verify_legendre_duality, verify_likelihood_bregman, fisher_metric

LOGPI = np.log(np.array([0.2, 0.5, 0.3]))


def fam_cases():
    return [
        ("Bernoulli", Bernoulli(), np.array([[-3.0], [0.0], [2.5]]), [0, 1]),
        ("Poisson", Poisson(), np.array([[np.log(0.7)], [np.log(2.0)], [np.log(6.0)]]),
         [0, 1, 2, 3, 5]),
        ("Exponential", Exponential_(), np.array([[-0.5], [-1.5], [-4.0]]),
         [0.1, 0.5, 1.0, 2.5, 5.0]),
        ("Gaussian", GaussianKnownVar(1.0), np.array([[-3.0], [0.0], [3.0]]),
         [-3, -1, 0, 0.5, 1, 2, 3.5]),
        ("GaussianMV", GaussianMeanVar(), np.array([[-1.0, -1.0], [0.0, -0.5], [2.0, -2.0]]),
         [-2, -0.5, 0, 1, 2.5]),
    ]


# -- Claim 1: attention posterior == exact Bayes posterior (machine precision) --
@pytest.mark.parametrize("name,fam,etas,xs", fam_cases())
def test_c1_attention_equals_bayes(name, fam, etas, xs):
    worst = 0.0
    for x in xs:
        pa = attention_posterior(fam, x, etas, LOGPI)
        pb = exact_bayes_posterior(fam, x, etas, LOGPI)
        worst = max(worst, float(np.max(np.abs(pa - pb))))
    assert worst < 1e-9, (name, worst)


# -- Claim 1: attention value output == posterior mean E[mu_Z | x] --
@pytest.mark.parametrize("name,fam,etas,xs", fam_cases())
def test_c1_posterior_means(name, fam, etas, xs):
    worst = 0.0
    for x in xs:
        avo = np.atleast_1d(attention_value_output(fam, x, etas, LOGPI))
        p = exact_bayes_posterior(fam, x, etas, LOGPI)
        mus = np.array([fam.grad_A(e) for e in etas])
        ref = np.atleast_1d(p @ mus)
        worst = max(worst, float(np.max(np.abs(avo - ref))))
    assert worst < 1e-9, (name, worst)


# -- Claim 1: with a uniform prior, the bias term reduces to -A(eta_z) -------
def test_c1_uniform_prior():
    fam = GaussianKnownVar(1.0)
    etas = np.array([[-2.0], [0.0], [2.0]])
    logpi_u = np.log(np.ones(3) / 3)
    g = attention_logits(fam, 1.0, etas, logpi_u)
    # logit_z = -A(eta_z) + eta_z T(x); biases must equal log(1/3) - A(eta_z)
    expected_bias = logpi_u - np.array([fam.A(e) for e in etas])
    np.testing.assert_allclose(g - (etas @ fam.T(1.0)), expected_bias, atol=1e-12)


# -- Claim 2 (=>): every head posterior is log-linear in T(x) ----------------
@pytest.mark.parametrize("name,fam,etas,xs",
                         [(n, f, e, list(np.linspace(-2, 2, 9))) for n, f, e, _ in fam_cases()
                          if f.dim == 1])
def test_c2_head_is_loglinear(name, fam, etas, xs):
    keys = etas
    biases = LOGPI - np.array([fam.A(e) for e in etas])
    ok, res = is_loglinear_in_T(fam, keys, biases, xs)
    assert ok, (name, res)


# -- Claim 2 (<=): every log-linear posterior is realised by a head ----------
def test_c2_loglinear_is_head():
    W = np.array([[1.0, -1.0, 0.5]]).T
    a = np.array([0.3, -0.4, 0.1])
    keys, biases = loglinear_to_head(W, a)
    worst = 0.0
    for t in [0.0, 0.5, 1.7, -0.9]:
        logits = keys[:, 0] * t + biases
        head = np.exp(logits - logits.max()); head /= head.sum()
        ll = np.exp(a + W[:, 0] * t); ll /= ll.sum()
        worst = max(worst, float(np.max(np.abs(head - ll))))
    assert worst < 1e-12


# -- Negative control: a non-log-linear (quadratic) posterior is unrepresentable
def test_negative_nonloglinear():
    assert negative_nonloglinear_is_unrepresentable()


# -- Supporting: exponential-family duality A*(mu)+A(eta)=<eta,mu> -------------
@pytest.mark.parametrize("name,fam,etas,xs",
                         [(n, f, e, _) for n, f, e, _ in fam_cases() if f.dim == 1])
def test_legendre_duality(name, fam, etas, xs):
    assert verify_legendre_duality(fam, etas) < 1e-6


# -- Supporting: likelihood-as-Bregman-divergence identity --------------------
@pytest.mark.parametrize("name,fam,etas,xs",
                         [(n, f, e, _) for n, f, e, _ in fam_cases() if f.dim == 1])
def test_bregman_identity(name, fam, etas, xs):
    mu0 = {"Bernoulli": 0.5, "Poisson": 1.0, "Exponential": 0.7,
           "Gaussian": 0.3}.get(name, 0.3)
    assert verify_likelihood_bregman(fam, mu0, etas) < 1e-6


# -- Supporting: Fisher information matrix G(eta)=nabla^2 A(eta) is SPD -------
def test_fisher_metric_spd():
    fam = GaussianKnownVar(1.0)
    G = fisher_metric(fam, np.array([1.0]))
    assert G[0, 0] > 0
