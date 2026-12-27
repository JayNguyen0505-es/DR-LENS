"""Pooled pixel precision-recall from logit histograms."""
import numpy as np

LIMIT, BINS = 30.0, 12000


def logit_histogram(z, y):
    b = np.clip(((z + LIMIT) / (2 * LIMIT) * BINS).astype(np.int64), 0, BINS - 1)
    return np.stack([np.bincount(b[y], minlength=BINS), np.bincount(b[~y], minlength=BINS)])


def aupr(h):
    """Area under the precision-recall curve of the pooled pixels."""
    tp, fp = np.cumsum(h[0][::-1]).astype(float), np.cumsum(h[1][::-1]).astype(float)
    if tp[-1] == 0:
        return float("nan")
    keep = (tp + fp) > 0
    precision, recall = tp[keep] / (tp[keep] + fp[keep]), tp[keep] / tp[-1]
    return float(np.trapezoid(np.r_[precision[0], precision], np.r_[0.0, recall]))
