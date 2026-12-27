"""Candidate rules, ordered from simple to complex, with their complexity charges."""
import numpy as np

from . import features
from .config import ALPHA_GRID, C_GRID, CORN_LAMBDA_GRID, LINK_SCALE, TAU_GRID
from .heads import anchored, corn, unanchored
from .metrics import decode
from .thresholds import refit_cuts
from scipy.special import expit

THRESHOLD = ("threshold", "", 0.0, 0.0)
HEADS = ("unanchored", "anchored10", "anchored78", "corn")


def candidates():
    """(kind, feature family, first penalty, second penalty); simplest first."""
    out = [THRESHOLD]
    out += [("unanchored", "basic", c, 0.0) for c in sorted(C_GRID)]
    out += [("anchored", fam, a, t) for fam in ("basic", "all")
            for a in sorted(ALPHA_GRID, reverse=True) for t in sorted(TAU_GRID)]
    out += [("corn", fam, a, lam) for fam in ("basic", "all")
            for lam in sorted(CORN_LAMBDA_GRID, reverse=True) for a in sorted(ALPHA_GRID, reverse=True)]
    return out


def head_name(spec):
    if spec[0] == "anchored":
        return "anchored10" if spec[1] == "basic" else "anchored78"
    return spec[0]


def charge(spec, n):
    """Complexity charge in QWK units; it shrinks as labels accumulate."""
    if spec[0] == "threshold":
        return 0.0
    base = 0.05 if n <= 40 else 0.005 * 80 / n
    wide = 0.002 * 80 / n
    if spec[0] == "corn":
        return 2 * (base + wide)
    return base + (wide if spec[1] == "all" else 0)


def fit_raw(s, x, y, anchor, spec, score_only=False):
    """Fit one head. `score_only` gives the restriction without lesion features."""
    kind, family, a, b = spec
    xx = np.empty((len(s), 0)) if score_only else features.select(x, family)
    tt = np.array([], dtype=int) if score_only else features.types(family)
    if kind == "unanchored":
        return unanchored.fit(s, xx, y, len(anchor) + 1, a)
    if kind == "corn":
        return corn.fit(s, xx, y, anchor, tt, a, b)
    return anchored.fit(s, xx, y, anchor, tt, a, b)


def expected_grade(s, x, h, spec):
    xx = features.select(x, spec[1])
    if spec[0] == "corn":
        return corn.survival(s, xx, h).sum(1)
    eta, scale = _predictor(s, xx, h, spec)
    return len(h["theta"]) - expit((h["theta"][None, :] - eta[:, None]) / scale).sum(1)


def _predictor(s, xx, h, spec):
    if spec[0] == "unanchored":
        return unanchored.linear_predictor(s, xx, h), 1.0
    return anchored.linear_predictor(s, xx, h), LINK_SCALE


def probabilities(s, x, h, spec):
    xx = features.select(x, spec[1])
    n = len(s)
    if spec[0] == "corn":
        p = -np.diff(np.c_[np.ones(n), corn.survival(s, xx, h), np.zeros(n)], axis=1)
    else:
        eta, scale = _predictor(s, xx, h, spec)
        p = np.diff(np.c_[np.zeros(n), expit((h["theta"][None, :] - eta[:, None]) / scale), np.ones(n)], axis=1)
    return np.maximum(p, 0.0)


def fit(s, x, y, anchor, spec):
    """Head plus its bootstrap-averaged decoder."""
    h = fit_raw(s, x, y, anchor, spec)
    h["cuts"] = refit_cuts(y, expected_grade(s, x, h, spec), len(anchor) + 1)
    return h


def predict(s, x, h, spec):
    return decode(expected_grade(s, x, h, spec), h["cuts"])


def without_lesions(h):
    """The same head and decoder with every lesion coefficient set to zero."""
    h = dict(h)
    if h["kind"] == "corn":
        b = h["boundary_beta"].copy()
        b[:, 1:] = 0
        h["boundary_beta"] = b
    else:
        b = h["beta"].copy()
        b[1:] = 0
        h["beta"] = b
    return h


def lesion_mass(h, spec):
    """Share of the absolute coefficient mass held by each lesion type (MA, HE, EX, SE)."""
    b = np.abs(h["boundary_beta"][:, 1:]).sum(0) if h["kind"] == "corn" else np.abs(h["beta"][1:])
    mass = np.bincount(features.types(spec[1]), weights=b, minlength=4)
    return mass / mass.sum() if mass.sum() > 1e-8 else np.zeros(4)
