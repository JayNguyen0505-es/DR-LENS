"""One-rule ablation: the simplest candidate within one paired standard error of the best."""
import numpy as np

from .metrics import qwk


def paired_bootstrap(y, predictions, groups, resamples=200, seed=42):
    """QWK of every candidate on the same group-bootstrap resamples."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(predictions, dtype=float)
    unique, index = np.unique(groups, return_inverse=True)
    g_count = len(unique)

    def aggregate(v):
        v = np.asarray(v, dtype=float).reshape(-1, p.shape[1])
        out = np.zeros((len(v), g_count))
        for j in range(g_count):
            out[:, j] = v[:, index == j].sum(1)
        return out

    n = np.bincount(index)
    ys, yy = aggregate(y)[0], aggregate(y * y)[0]
    ps, pp, yp = aggregate(p), aggregate(p * p), aggregate(p * y)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, resamples, 100):
        b = min(100, resamples - start)
        w = np.asarray([np.bincount(rng.integers(g_count, size=g_count), minlength=g_count) for _ in range(b)], float)
        ns, sy, syy = w @ n, w @ ys, w @ yy
        sp, sp2, syp = w @ ps.T, w @ pp.T, w @ yp.T
        numerator = syy[:, None] + sp2 - 2 * syp
        denominator = syy[:, None] + sp2 - 2 * sy[:, None] * sp / ns[:, None]
        draws.append(1 - np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator > 1e-14))
    return np.concatenate(draws)


def best_index(values):
    """First index whose value is not beaten by more than rounding error."""
    best = 0
    for j in range(1, len(values)):
        if values[j] > values[best] + 1e-12:
            best = j
    return best


def one_standard_error(y, predictions, groups, charges):
    """Index of the selected candidate. Candidates must be ordered from simple to complex."""
    utility = np.asarray([qwk(y, row) for row in predictions]) - charges
    best = best_index(utility)
    boot = paired_bootstrap(y, predictions, groups) - charges[None, :]
    se = np.std(boot[:, [best]] - boot, axis=0, ddof=1)
    return int(np.flatnonzero(utility[best] - utility <= se + 1e-12)[0])
