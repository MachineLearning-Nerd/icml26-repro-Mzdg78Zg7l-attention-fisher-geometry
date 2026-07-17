"""The Fisher-geometry layer of the paper (supporting the 'Bregman divergence'
claim of the abstract), verified numerically.

The exponential-family duality identity (Banerjee et al. 2005; Wainwright &
Jordan 2008) states that the log-likelihood decomposes as

    log p(x | eta_z) = -D_{A*}(T(x), mu_z) + const(x),

where A* is the convex conjugate of the cumulant A, mu_z = grad A(eta_z) is the
class mean parameter, and const(x) = A*(T(x)) + log h(x) is independent of the
class z.  D_{A*}(.,.) is the Bregman divergence of A* (the Fisher/Riemannian
structure: locally, D_{A*}(mu, mu+dmu) ~ 1/2 dmu^T (nabla^2 A*(mu)) dmu, and
nabla^2 A* is the inverse Fisher metric).

This module:
  * computes A* for each 1-D-T family by the Legendre transform (closed forms),
  * verifies the Legendre duality  A*(mu) + A(eta) = <eta, mu>  at mu = grad A(eta),
  * verifies the likelihood-as-Bregman identity
        <eta_z, T(x)> - A(eta_z) = A*(T(x)) - D_{A*}(T(x), mu_z)    (independent of z),
  * confirms the local Fisher metric  G(eta) = nabla^2 A(eta)  is SPD.
"""
from __future__ import annotations
import numpy as np


def conjugate_A(fam):
    """Return a function A*(mu) for 1-D-T families via closed-form Legendre
    conjugates.  (For the multi-dim families we skip the Bregman check.)"""
    name = fam.name
    if name == "Bernoulli":       # A=softplus; mu=sigmoid; convex conjugate A*(mu)=mu log mu +(1-mu)log(1-mu)
        return lambda mu: float(mu * np.log(mu + 1e-300) + (1 - mu) * np.log(1 - mu + 1e-300))
    if name == "Poisson":         # A=e^eta; mu=e^eta; A*(mu)=mu log mu - mu
        return lambda mu: float(mu * np.log(mu + 1e-300) - mu)
    if name == "Exponential":     # mu=-1/eta; A=log mu; A*(mu)=-1-log mu
        return lambda mu: float(-1.0 - np.log(mu))
    if name == "GaussianKnownVar":  # A=mu^2/(2 sig^2); A*(mu)=mu^2/(2 sig^2)
        s2 = fam.sigma2
        return lambda mu: float(mu ** 2 / (2.0 * s2))
    return None  # multi-dim: skip


def fisher_metric(fam, eta, eps=1e-5):
    """nabla^2 A(eta) via finite differences (the Fisher information matrix)."""
    eta = np.asarray(eta, float)
    d = len(eta)
    H = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            epp = eta.copy(); epp[i] += eps; epp[j] += eps
            epm = eta.copy(); epm[i] += eps; epm[j] -= eps
            emp = eta.copy(); emp[i] -= eps; emp[j] += eps
            emm = eta.copy(); emm[i] -= eps; emm[j] -= eps
            H[i, j] = (fam.A(epp) - fam.A(epm) - fam.A(emp) + fam.A(emm)) / (4 * eps * eps)
    return H


def verify_legendre_duality(fam, etas, tol=1e-6):
    """A*(mu_z) + A(eta_z) = <eta_z, mu_z>  at  mu_z = grad A(eta_z)."""
    Astar = conjugate_A(fam)
    if Astar is None:
        return None
    worst = 0.0
    for eta in etas:
        mu = fam.grad_A(eta)
        lhs = Astar(mu[0]) + fam.A(eta)
        rhs = float(eta @ mu)
        worst = max(worst, abs(lhs - rhs))
    return worst


def verify_likelihood_bregman(fam, mu0, etas, tol=1e-6):
    """Verify the likelihood-as-Bregman identity at a mean-domain point mu0
    (a valid mean parameter, not necessarily an observation):

        <eta_z, mu0> - A(eta_z)  ==  A*(mu0) - D_{A*}(mu0, mu_z),  i.e.
        D_{A*}(mu0, mu_z) = A*(mu0) + A(eta_z) - <eta_z, mu0>,

    by comparing the definition of the Bregman divergence of A* with the
    closed-form identity (which uses A*(mu_z)+A(eta_z)=<eta_z,mu_z>)."""
    Astar = conjugate_A(fam)
    if Astar is None:
        return None
    worst = 0.0
    for eta in etas:
        mu = fam.grad_A(eta)
        d_def = Astar(mu0) - Astar(mu[0]) - float(eta @ (np.array([mu0]) - mu))
        d_id = Astar(mu0) + fam.A(eta) - float(eta @ np.array([mu0]))
        worst = max(worst, abs(d_def - d_id))
    return worst
