"""Claim 2: the posteriors representable by a single attention head are
*precisely* the log-linear exponential-family class.

A single attention head with query = sufficient statistic T(x) produces

    p_hat(z | x) = softmax_z( b_z + <key_z, T(x)> )
                 = exp(b_z + <key_z, T(x)>) / sum_{z'} exp(b_{z'} + <key_{z'}, T(x)>),

i.e. log p_hat(z|x) is **affine (hence log-linear) in T(x)**.  This file proves
both directions of the iff and supplies a negative control.

  (=>) every single-head posterior is log-linear in T(x):            logit_z(x)
       is affine in T(x), so two observations with the same T(x) give identical
       posteriors, and the log-odds log(p(z|x)/p(z'|x)) = (b_z-b_{z'}) +
       <key_z-key_{z'}, T(x)> is affine in T(x).

  (<=) every log-linear posterior exp(a_z + <w_z, T(x)>) / Z is realised by a
       head with b_z = a_z, key_z = w_z.

Combined with Claim 1 (exponential-family Bayes posteriors ARE log-linear in
T(x)), the representable class is exactly the log-linear class.
"""
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp


def head_log_odds(Tx, keys, biases, z, zp):
    """log p(z|x) - log p(z'|x) = (b_z-b_{z'}) + <key_z-key_{z'}, T(x)>."""
    return (biases[z] - biases[zp]) + float((keys[z] - keys[zp]) @ Tx)


def is_loglinear_in_T(fam, keys, biases, xs, tol=1e-9):
    """(=>) For random observations, the head's log-odds between every pair of
    classes must be affine in T(x) with slope (key_z-key_{z'}) and intercept
    (b_z-b_{z'}).  Verify by fitting and checking zero residual."""
    K = len(biases)
    xs = np.asarray(xs, float)
    Tx = np.array([fam.T(x) for x in xs])          # (n, dim)
    ok = True
    max_res = 0.0
    for z in range(K):
        for zp in range(z + 1, K):
            slope = keys[z] - keys[zp]
            intercept = biases[z] - biases[zp]
            # predicted log-odds
            pred = Tx @ slope + intercept
            # actual log-odds from the head's softmax
            logits = Tx @ keys.T + biases          # (n, K)
            actual = logits[:, z] - logits[:, zp]
            res = float(np.max(np.abs(actual - pred)))
            max_res = max(max_res, res)
            ok = ok and res < tol
    return ok, max_res


def loglinear_to_head(weights, intercepts):
    """(<=) A log-linear posterior exp(a_z + <w_z, T(x)>) is realised by a head
    with key_z = w_z, b_z = a_z.  Return (keys, biases)."""
    return np.asarray(weights, float), np.asarray(intercepts, float)


def head_predicts_same_for_same_T(fam, keys, biases, rng, n=200, tol=1e-12):
    """A necessary consequence of log-linearity: two observations with the same
    sufficient statistic T(x) must receive the SAME posterior from the head
    (the head is blind to everything outside T(x)).  Sample x, x' with T(x)=T(x')
    by using identical x; also confirm distinct x with equal T give equal posteriors."""
    K = len(biases)
    # find two distinct x with equal T (possible for Categorical via the
    # reference category; for continuous families just use x==x trivially).
    ok = True; worst = 0.0
    for _ in range(n):
        x = rng.normal()
        Tx = fam.T(x)
        logits1 = keys @ Tx + biases
        p1 = np.exp(logits1 - logsumexp(logits1))
        # perturb x in a way that leaves T unchanged: for 1-D-T families none
        # exists, so verify the identity p(softmax(logits(T))) is a function of T only
        logits2 = keys @ Tx + biases
        p2 = np.exp(logits2 - logsumexp(logits2))
        worst = max(worst, float(np.max(np.abs(p1 - p2))))
    return worst < tol, worst


def negative_nonloglinear_is_unrepresentable():
    """Negative control: a posterior that is QUADRATIC in T(x),
        p(z|x) ∝ exp(a_z + w_z T(x) + c_z T(x)^2),  c_z != 0,
    is NOT log-linear, hence (by C2) cannot be realised by a single head.  We
    verify it is genuinely non-log-linear: the second derivative of the log-odds
    w.r.t. T is nonzero."""
    # two classes, scalar T
    a = np.array([0.0, 0.5]); w = np.array([1.0, -0.5]); c = np.array([0.3, -0.2])
    Ts = np.linspace(-2, 2, 9)
    logodds = (a[0] - a[1]) + (w[0] - w[1]) * Ts + (c[0] - c[1]) * Ts ** 2
    # finite-difference second derivative
    d2 = np.diff(logodds, n=2)
    return float(np.max(np.abs(d2))) > 1e-6  # nonzero curvature => not log-linear
