"""Repeated-CV summaries and the paired group bootstrap."""
import numpy as np

from .metrics import qwk


def summarise(y, predictions, protected=3):
    """`predictions`: repeats x images. Metrics are averaged over the repeats."""
    y = np.asarray(y)
    p = np.asarray(predictions)
    high = y >= protected
    return dict(
        qwk=float(np.mean([qwk(y, row) for row in p])),
        accuracy=float(np.mean(p == y)),
        far_errors=float(np.mean(np.abs(p.astype(int) - y) >= 2)),
        under_grading=float(np.mean(p[:, high] < protected)) if high.any() else None,
        over_call=float(np.mean(p[:, ~high] >= protected)) if (~high).any() else None,
    )


def paired_bootstrap(y, a, b, groups, resamples=2000, seed=42):
    """QWK difference a - b with a 95% interval and a two-sided p-value.

    Whole groups are resampled and all repeated predictions of an image stay together.
    """
    y = np.asarray(y, dtype=float)
    stack = np.stack([np.asarray(a, dtype=float), np.asarray(b, dtype=float)])
    unique, index = np.unique(groups, return_inverse=True)
    g_count, (_, repeats, n_images) = len(unique), stack.shape

    def aggregate(v):
        v = np.asarray(v, dtype=float).reshape(-1, n_images)
        out = np.zeros((len(v), g_count))
        for j in range(g_count):
            out[:, j] = v[:, index == j].sum(1)
        return out

    n, ys, yy = np.bincount(index), aggregate(y)[0], aggregate(y * y)[0]
    ps, pp, yp = aggregate(stack), aggregate(stack * stack), aggregate(stack * y)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, resamples, 100):
        k = min(100, resamples - start)
        w = np.asarray([np.bincount(rng.integers(g_count, size=g_count), minlength=g_count) for _ in range(k)], float)
        ns, sy, syy = w @ n, w @ ys, w @ yy
        sp, sp2, syp = [(w @ m.T).reshape(k, 2, repeats) for m in (ps, pp, yp)]
        numerator = syy[:, None, None] + sp2 - 2 * syp
        denominator = syy[:, None, None] + sp2 - 2 * sy[:, None, None] * sp / ns[:, None, None]
        draws.append((1 - np.divide(numerator, denominator, out=np.ones_like(numerator),
                                    where=denominator > 1e-14)).mean(2))
    q = np.concatenate(draws)
    difference = q[:, 0] - q[:, 1]
    point = np.mean([qwk(y, r) for r in stack[0]]) - np.mean([qwk(y, r) for r in stack[1]])
    low, high = np.percentile(difference, [2.5, 97.5])
    p_value = (1 + np.sum(np.abs(difference - point) >= abs(point))) / (resamples + 1)
    return dict(difference=float(point), ci95=[float(low), float(high)], p_value=float(p_value))


def holm(p_values):
    """Holm-adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty(len(p))
    out[order] = adjusted
    return out
