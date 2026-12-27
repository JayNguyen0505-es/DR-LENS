"""Source-anchored proportional-odds head: the score plus a ridge-penalised lesion margin."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..config import LINK_SCALE


def _thresholds(a, m):
    return np.r_[a[0], a[0] + np.cumsum(np.logaddexp(0, a[1:m]) + 1e-6)]


def _objective(a, z, y, s, anchor, tau, penalty):
    m = len(anchor)
    t = _thresholds(a, m)
    b = a[m:]
    eta = s + z @ b
    c = expit((t[None, :] - eta[:, None]) / LINK_SCALE)
    d = c * (1 - c) / LINK_SCALE
    n = len(y)
    p = np.maximum(np.diff(np.c_[np.zeros(n), c, np.ones(n)], axis=1)[np.arange(n), y], 1e-12)
    g = np.column_stack([-((y == j).astype(float) - (y == j + 1).astype(float)) / p * d[:, j] for j in range(m)])
    gt = g.sum(0) + (t - anchor) / tau ** 2
    gb = -z.T @ g.sum(1) + penalty * b
    loss = -np.log(p).sum() + 0.5 * np.sum((t - anchor) ** 2) / tau ** 2 + 0.5 * np.dot(penalty, b * b)
    grad = np.r_[gt.sum(), expit(a[1:m]) * np.cumsum(gt[::-1])[::-1][1:], gb]
    return float(loss), grad


def standardise(s, x):
    raw = np.c_[s, x]
    mean, sd = raw.mean(0), raw.std(0)
    sd[sd < 1e-10] = 1
    return (raw - mean) / sd, mean, sd


def group_penalty(n, alpha, types):
    """One group per lesion type and one for the score; each is weighted by its size."""
    groups = np.r_[-1, types]
    return n * alpha * np.array([np.sum(groups == g) for g in groups])


def fit(s, x, y, anchor, types, alpha, tau):
    z, mean, sd = standardise(s, x)
    m = len(anchor)
    penalty = group_penalty(len(y), alpha, types)
    start = np.r_[anchor[0], np.log(np.expm1(np.maximum(np.diff(anchor) - 1e-6, 1e-8))), np.zeros(z.shape[1])]
    opt = minimize(_objective, start, args=(z, y, s, anchor, tau, penalty), jac=True, method="L-BFGS-B",
                   bounds=[(-25.0, 25.0)] * m + [(-50.0, 50.0)] * z.shape[1],
                   options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-6, "maxls": 40})
    assert np.isfinite(opt.x).all() and np.isfinite(opt.fun)
    return dict(kind="anchored", theta=_thresholds(opt.x, m), beta=opt.x[m:], mean=mean, sd=sd,
                loss=float(opt.fun), success=bool(opt.success))


def linear_predictor(s, x, h):
    return s + ((np.c_[s, x] - h["mean"]) / h["sd"]) @ h["beta"]
