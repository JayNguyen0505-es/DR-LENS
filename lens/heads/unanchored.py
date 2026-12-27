"""Proportional-odds head on the score and the basic features, without a source anchor."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


def _thresholds(par, m):
    return np.r_[par[0], par[0] + np.cumsum(np.logaddexp(0, par[1:m]) + 1e-6)]


def _objective(par, z, y, penalty, classes):
    m = classes - 1
    theta = _thresholds(par, m)
    beta = par[m:]
    cumulative = expit(theta[None, :] - (z @ beta)[:, None])
    density = cumulative * (1 - cumulative)
    prob = np.diff(np.c_[np.zeros(len(y)), cumulative, np.ones(len(y))], axis=1)
    observed = np.maximum(prob[np.arange(len(y)), y], 1e-12)
    loss = -np.log(observed).mean() + 0.5 * penalty * np.dot(beta, beta) + 1e-8 * np.sum(theta ** 2)
    g = np.empty((len(y), m))
    for j in range(m):
        g[:, j] = -((y == j).astype(float) - (y == j + 1).astype(float)) / observed * density[:, j] / len(y)
    gt = g.sum(0) + 2e-8 * theta
    gradient = np.zeros_like(par)
    gradient[0] = gt.sum()
    for k in range(m - 1):
        gradient[k + 1] = expit(par[k + 1]) * gt[k + 1:].sum()
    gradient[m:] = -z.T @ g.sum(1) + penalty * beta
    return float(loss), gradient


def fit(s, x, y, classes, c):
    raw = np.c_[s, x]
    penalty = 1 / (c * len(y))
    scaler = StandardScaler().fit(raw)
    z = scaler.transform(raw)
    m = classes - 1
    counts = np.bincount(y, minlength=classes) + 0.5
    p = np.cumsum(counts)[:m] / counts.sum()
    theta = np.log(p / (1 - p))
    gap = np.maximum(np.diff(theta) - 1e-6, 1e-8)
    start = np.r_[theta[0], np.log(np.expm1(gap)), np.zeros(raw.shape[1])]
    opt = minimize(_objective, start, args=(z, y, penalty, classes), jac=True, method="L-BFGS-B",
                   bounds=[(-20.0, 20.0)] * m + [(-50.0, 50.0)] * raw.shape[1],
                   options={"maxiter": 400, "ftol": 1e-10, "gtol": 1e-7})
    assert np.isfinite(opt.x).all() and np.isfinite(opt.fun)
    return dict(kind="unanchored", mean=scaler.mean_, scale=scaler.scale_, theta=_thresholds(opt.x, m),
                beta=opt.x[m:], loss=float(opt.fun), success=bool(opt.success))


def linear_predictor(s, x, h):
    return ((np.c_[s, x] - h["mean"]) / h["scale"]) @ h["beta"]
