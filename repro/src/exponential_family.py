"""Exponential families for the "Attention Implements the Fisher Geometry of
Exponential Families" reproduction (Rubacher, ICML 2026, Mzdg78Zg7l).

Each family provides the four objects of an exponential family
    p(x | eta) = h(x) * exp( <eta, T(x)> - A(eta) ):
  * natural parameter `eta` (vector),
  * sufficient statistic `T(x)` (vector, same length as eta),
  * log-partition / cumulant `A(eta)`,
  * mean parameter `mu = grad A(eta)`  (mean of T under p(.|eta)).

The latent symbol z indexes the natural parameter eta_z.  Concretely this is a
mixture: pick z ~ pi, then x ~ p(. | eta_z).  The Bayes posterior p(z | x) is
what a single attention head is claimed to implement exactly.

All math is standard (Brown 1986; Wainwright & Jordan 2008) and implemented in
closed form so that every quantity is exact to machine precision.
"""
from __future__ import annotations
import numpy as np
from scipy.special import gammaln, logsumexp


class ExponentialFamily:
    """Base.  Subclasses implement _A, _grad_A, _T, _log_base, _sample."""
    name = "base"
    dim = 1  # dimension of the sufficient statistic

    def A(self, eta):
        raise NotImplementedError

    def grad_A(self, eta):
        raise NotImplementedError

    def T(self, x):
        raise NotImplementedError

    def log_base(self, x):
        # log h(x); may depend on x and the family but NOT on eta (the class)
        return 0.0

    def loglik(self, x, eta):
        """log p(x | eta) = log h(x) + <eta, T(x)> - A(eta)."""
        eta = np.asarray(eta, float)
        return self.log_base(x) + float(eta @ self.T(x)) - self.A(eta)

    def mean(self, eta):
        return self.grad_A(eta)


class Bernoulli(ExponentialFamily):
    """x in {0,1}; eta = log(p/(1-p)); A(eta) = log(1+e^eta); mu = sigmoid(eta)."""
    name, dim = "Bernoulli", 1

    def A(self, eta): return float(np.logaddexp(0.0, eta[0]))
    def grad_A(self, eta): return np.array([1.0 / (1.0 + np.exp(-eta[0]))])
    def T(self, x): return np.array([float(x)])
    def log_base(self, x): return 0.0


class Poisson(ExponentialFamily):
    """x in N; eta = log(lambda); A(eta) = e^eta; mu = e^eta."""
    name, dim = "Poisson", 1

    def A(self, eta): return float(np.exp(eta[0]))
    def grad_A(self, eta): return np.array([float(np.exp(eta[0]))])
    def T(self, x): return np.array([float(x)])
    def log_base(self, x): return -gammaln(x + 1.0)


class Exponential_(ExponentialFamily):
    """x>0 with rate lambda=-eta (eta<0); A(eta)=-log(-eta); mu=-1/eta=1/lambda."""
    name, dim = "Exponential", 1

    def A(self, eta): return float(-np.log(-eta[0]))
    def grad_A(self, eta): return np.array([-1.0 / eta[0]])
    def T(self, x): return np.array([float(x)])
    def log_base(self, x): return 0.0


class GaussianKnownVar(ExponentialFamily):
    """x in R, known variance sigma^2; eta = mu/sigma^2; A(eta)=eta^2 sigma^2/2;
    mu = eta sigma^2 (= the mean)."""
    name, dim = "GaussianKnownVar", 1

    def __init__(self, sigma2=1.0):
        self.sigma2 = float(sigma2)

    def A(self, eta): return 0.5 * eta[0] ** 2 * self.sigma2
    def grad_A(self, eta): return np.array([eta[0] * self.sigma2])
    def T(self, x): return np.array([float(x)])
    def log_base(self, x):
        return -0.5 * np.log(2 * np.pi * self.sigma2) - float(x) ** 2 / (2 * self.sigma2)


class GaussianMeanVar(ExponentialFamily):
    """x in R, BOTH mean and variance unknown.  Natural param eta=(mu/sigma^2,
    -1/(2 sigma^2)); sufficient stat T(x)=(x, x^2);
    A(eta) = -mu^2/(4*eta2*sigma^2) ... = -eta0^2/(4 eta2); mu=(eta0/(-2eta2), ...).
    Mean params = (E[x], E[x^2]) = (mu, mu^2+sigma^2)."""
    name, dim = "GaussianMeanVar", 2

    def A(self, eta):
        e0, e2 = eta[0], eta[1]            # e2 = -1/(2 sigma^2) < 0
        return -e0 * e0 / (4.0 * e2) - 0.5 * np.log(-2.0 * e2)

    def grad_A(self, eta):
        e0, e2 = eta[0], eta[1]
        d0 = -e0 / (2.0 * e2)              # = mu
        d2 = e0 * e0 / (4.0 * e2 * e2) - 1.0 / (2.0 * e2)  # = mu^2 + sigma^2
        return np.array([d0, d2])

    def T(self, x): return np.array([float(x), float(x) ** 2])
    def log_base(self, x): return -0.5 * np.log(2 * np.pi)


class Categorical(ExponentialFamily):
    """x in {0,...,K-1}; T(x) = one-hot of length K-1 (last category is the
    reference); eta_j = log(p_j / p_K); A(eta) = log(1 + sum e^eta);
    mu_j = e^eta_j/(1+sum e^eta)."""
    name = "Categorical"

    def __init__(self, K):
        self.K = int(K); self.dim = K - 1

    def A(self, eta): return float(np.logaddexp(0.0, np.sum(eta))) if self.dim > 0 else 0.0
    def grad_A(self, eta):
        s = float(np.sum(np.exp(eta))) if self.dim > 0 else 0.0
        return np.exp(eta) / (1.0 + s) if self.dim > 0 else np.array([])
    def T(self, x):
        v = np.zeros(self.dim)
        if x < self.K - 1:
            v[x] = 1.0
        return v
    def log_base(self, x): return 0.0
    def probs(self, eta):
        # full K-dim probability vector (for sampling / reference)
        logits = np.concatenate([eta, [0.0]]) if self.dim > 0 else np.array([0.0])
        e = np.exp(logits - logits.max())
        return e / e.sum()


def exact_bayes_posterior(fam, x, etas, logpi):
    """Reference Bayes posterior p(z|x) computed by *direct* normalization of
    pi_z * p(x | eta_z).  Independent of any attention construction.

    etas : (K, dim) array of natural parameters per class.
    logpi: (K,)  log prior.
    Returns the length-K posterior."""
    etas = np.atleast_2d(np.asarray(etas, float))
    ll = np.array([fam.loglik(x, etas[z]) for z in range(len(etas))])
    log_post = logpi + ll
    return np.exp(log_post - logsumexp(log_post))


def attention_logits(fam, x, etas, logpi):
    """The paper's attention logits: logit_z = log pi_z + <eta_z, T(x)> - A(eta_z).

    This is exactly 'logits = log prior + log-likelihood' because
    log p(x|eta_z) = log h(x) + <eta_z, T(x)> - A(eta_z), and h(x) is the same
    for every z so it drops out of the softmax.  Setting the head's
    (query=T(x), key_z=eta_z, bias_z = log pi_z - A(eta_z)) realises it."""
    etas = np.atleast_2d(np.asarray(etas, float))
    Tx = fam.T(x)
    return logpi + etas @ Tx - np.array([fam.A(etas[z]) for z in range(len(etas))])


def attention_posterior(fam, x, etas, logpi):
    """Softmax over the attention logits -> the head's posterior output."""
    g = attention_logits(fam, x, etas, logpi)
    return np.exp(g - logsumexp(g))


def attention_value_output(fam, x, etas, logpi):
    """The head's value-aggregated output with values v_z = mu_z = grad A(eta_z):
    sum_z p(z|x) mu_z = E[mu_Z | x], the posterior mean of the class mean
    parameter (the 'posterior means' the abstract mentions)."""
    p = attention_posterior(fam, x, etas, logpi)
    mus = np.array([fam.grad_A(etas[z]) for z in range(len(etas))])
    return p @ mus
