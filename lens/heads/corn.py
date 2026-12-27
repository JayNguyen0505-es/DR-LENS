"""CORN head: conditional exceedance probabilities, shrunk towards the source rule.

The conditional masks and the probability chaining are adapted from Sebastian Raschka's
MIT-licensed coral-pytorch (commit 9129c60, see third_party/). Method: Shi, Cao and Raschka,
Pattern Analysis and Applications 2023, doi:10.1007/s10044-023-01181-9.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from ..config import LINK_SCALE
from .anchored import group_penalty, standardise


def _conditional_sets(y, m):
    return [(y > j - 1, (y[y > j - 1] > j).astype(float)) for j in range(m)]


def _source_intercepts(reference_score, anchor):
    log_survival = -np.logaddexp(0.0, (np.asarray(anchor) - reference_score) / LINK_SCALE)
    log_conditional = log_survival - np.r_[0.0, log_survival[:-1]]
    return logit(np.clip(np.exp(log_conditional), 1e-6, 1 - 1e-6))


def _objective(par, z, y, a0, penalty, lam):
    m, p = len(a0), z.shape[1]
    a, b, d = par[:m], par[m:m + p], par[m + p:].reshape(m, p)
    ga, gw, loss = np.zeros(m), np.zeros((m, p)), 0.0
    for j, (mask, target) in enumerate(_conditional_sets(y, m)):
        if not len(target):
            continue
        x = z[mask]
        eta = a[j] + x @ (b + d[j])
        loss += np.sum(np.logaddexp(0.0, eta) - target * eta)
        residual = expit(eta) - target
        ga[j] = residual.sum()
        gw[j] = x.T @ residual
    loss += 0.5 * np.dot(penalty, b * b) + 0.5 * lam * np.sum(d * d) + 0.5 * np.sum((a - a0) ** 2) / 4.0
    ga += (a - a0) / 4.0
    gb = gw.sum(0) + penalty * b
    gd = gw + lam * d
    return float(loss), np.r_[ga, gb, gd.ravel()]


def fit(s, x, y, anchor, types, alpha, lam):
    z, mean, sd = standardise(s, x)
    m, p = len(anchor), z.shape[1]
    a0 = _source_intercepts(float(np.mean(s)), anchor)
    penalty = group_penalty(len(y), alpha, types)
    start = np.r_[a0, np.zeros(p + m * p)]
    opt = minimize(_objective, start, args=(z, np.asarray(y), a0, penalty, lam), jac=True, method="L-BFGS-B",
                   bounds=[(-25.0, 25.0)] * m + [(-50.0, 50.0)] * (p + m * p),
                   options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-6, "maxls": 40})
    assert np.isfinite(opt.x).all() and np.isfinite(opt.fun)
    b = opt.x[m:m + p]
    d = opt.x[m + p:].reshape(m, p)
    return dict(kind="corn", intercepts=opt.x[:m], boundary_beta=b[None, :] + d, mean=mean, sd=sd,
                loss=float(opt.fun), success=bool(opt.success))


def survival(s, x, h):
    """P(Y > j) for every boundary j."""
    z = (np.c_[s, x] - h["mean"]) / h["sd"]
    logits = h["intercepts"][None, :] + z @ h["boundary_beta"].T
    return np.cumprod(expit(logits), axis=1)
