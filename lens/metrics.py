"""Agreement metrics and score decoding."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score

from .config import LINK_SCALE


def qwk(y, p):
    """Quadratic weighted kappa, defined for absent grades too."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    d = np.mean(y * y) + np.mean(p * p) - 2 * y.mean() * p.mean()
    return float(1 - np.mean((y - p) ** 2) / d) if d > 1e-14 else 0.0


def decode(score, cuts):
    """Turn a continuous score into a grade. A score equal to a cut-point gets the upper grade."""
    return (np.asarray(score)[:, None] >= np.asarray(cuts)).sum(1).astype("int8")


def soft_probabilities(score, cuts, scale=LINK_SCALE):
    """Class probabilities from P(Y <= j) = sigmoid((cut_j - score) / scale).

    `cuts` holds one row for all images or one row per image.
    """
    score = np.asarray(score, dtype=float)
    cuts = np.atleast_2d(np.asarray(cuts, dtype=float))
    cumulative = expit((cuts - score[:, None]) / scale)
    n = len(score)
    return np.diff(np.c_[np.zeros(n), cumulative, np.ones(n)], axis=1)


def report(y, grade, probability=None, classes=5):
    """QWK, accuracy and macro F1 in %, and the AUCs when probabilities are given."""
    y, grade = np.asarray(y), np.asarray(grade)
    out = dict(
        n=len(y),
        qwk=qwk(y, grade),
        accuracy=100 * float(np.mean(y == grade)),
        macro_f1=100 * float(f1_score(y, grade, labels=range(classes), average="macro", zero_division=0)),
    )
    if probability is not None:
        out["auc_ovr"] = float(roc_auc_score(y, probability, multi_class="ovr", average="macro", labels=range(classes)))
        out["auc_referable"] = float(roc_auc_score(y >= 2, probability[:, 2:].sum(1)))
    return out
