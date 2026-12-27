"""Threshold refitting: Nelder-Mead cut-points averaged over bootstrap resamples."""
import numpy as np
from scipy.optimize import minimize

from .config import DECODER_BOOTSTRAPS
from .metrics import decode, qwk


def standard_cuts(classes):
    return np.arange(classes - 1, dtype=float) + 0.5


def coordinate_search(y, s, standard):
    """Exact coordinate search of the QWK over all split points of the score."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    order = np.argsort(s, kind="stable")
    ss, yy = s[order], y[order]
    unique = np.unique(ss)
    candidates = np.unique(np.r_[np.nextafter(unique[0], -np.inf), (unique[:-1] + unique[1:]) / 2,
                                 np.nextafter(unique[-1], np.inf), standard])
    idx = np.searchsorted(ss, candidates, side="left")
    cum = np.r_[0.0, np.cumsum(yy)]
    t = standard.copy()
    for _ in range(100):
        old = t.copy()
        for j in range(len(standard)):
            pred = decode(ss, t).astype(float)
            lo = -np.inf if j == 0 else t[j - 1]
            hi = np.inf if j == len(standard) - 1 else t[j + 1]
            valid = (candidates > lo) & (candidates < hi)
            c, ci = candidates[valid], idx[valid]
            cur = np.searchsorted(ss, t[j], side="left")
            dn = cur - ci
            dy = cum[cur] - cum[ci]
            sp = pred.sum() + dn
            sp2 = (pred * pred).sum() + (2 * j + 1) * dn
            err = ((yy - pred) ** 2).sum() + (2 * j + 1) * dn - 2 * dy
            den = (yy * yy).sum() + sp2 - 2 * yy.mean() * sp
            values = np.divide(err, den, out=np.ones_like(den), where=den > 0)
            tied = np.flatnonzero(np.isclose(values, values.min(), rtol=0, atol=1e-12))
            t[j] = c[min(tied, key=lambda k: ((c[k] - standard[j]) ** 2, c[k]))]
        if np.array_equal(old, t):
            break
    return t


def nelder_mead_cuts(y, s, standard):
    y, s = np.asarray(y), np.asarray(s)

    def objective(cuts):
        cuts = np.sort(cuts)
        if np.any(np.diff(cuts) <= 1e-8):
            return 10.0 + float(np.maximum(0, 1e-8 - np.diff(cuts)).sum())
        return -qwk(y, decode(s, cuts))

    trials = []
    for start in (standard.copy(), coordinate_search(y, s, standard)):
        result = minimize(objective, start, method="Nelder-Mead",
                          options={"maxiter": 600, "xatol": 1e-6, "fatol": 1e-9})
        for c in (start, np.sort(result.x)):
            if np.all(np.diff(c) > 1e-8):
                trials.append((objective(c), float(np.sum((c - standard) ** 2)), tuple(c)))
    return np.asarray(min(trials)[2])


def refit_cuts(y, s, classes, bootstraps=DECODER_BOOTSTRAPS, seed=42):
    """Cut-points averaged over bootstrap resamples of the labelled images."""
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    n = len(y)
    standard = standard_cuts(classes)
    takes = [rng.choice(n, n, replace=True) for _ in range(bootstraps)]
    return np.mean([nelder_mead_cuts(y[take], s[take], standard) for take in takes], axis=0)


def source_anchor(source_cuts, classes):
    """Carry the source cut-points to a target with `classes` grades.

    Five grades keep the source cut-points. Four grades replace the middle two by their mean.
    """
    t = np.asarray(source_cuts, dtype=float)
    boundaries = classes - 1
    u = np.linspace(0, len(t) - 1, boundaries) if boundaries > 1 else np.asarray([(len(t) - 1) / 2])
    return np.interp(u, np.arange(len(t)), t)
