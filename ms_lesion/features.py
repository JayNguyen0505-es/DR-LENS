"""The 78 lesion features: 10 basic and 68 spatial values from the probability maps of one photograph."""
import cv2
import numpy as np

MIN_COUNTS = (1, 4, 20)


def _components(mask):
    n, _, stats, centre = cv2.connectedComponentsWithStats(mask.astype("uint8"), connectivity=8)
    return n - 1, stats[1:, cv2.CC_STAT_AREA], centre[1:]


def basic(probability, landmarks=None):
    """Counts, areas and maxima of MA and HE, upper/lower HE counts, presence of EX and SE.

    The upper and lower halves meet at the image centre or, with `landmarks`, at the disc-fovea line.
    """
    h, w = probability.shape[1:]
    binary = probability >= 0.5
    parts = [_components(m) for m in binary]
    ma, he, ex, se = [p[0] for p in parts]
    centre = parts[1][2]
    if landmarks is None:
        side = centre[:, 1] < h / 2
    else:
        disc, axis = landmarks["disc"] * [w, h], landmarks["axis"] * [w, h]
        side = (centre[:, 0] - disc[0]) * axis[1] - (centre[:, 1] - disc[1]) * axis[0] >= 0
    upper = int(side.sum())
    return np.array([np.log1p(ma), np.log1p(he), binary[0].mean(), binary[1].mean(),
                     np.log1p(upper), np.log1p(he - upper), float(ex > 0), float(se > 0),
                     probability[0].max(), probability[1].max()], dtype=float)


def _quadrant(x, y, w, h):
    return (x - w / 2 >= 0).astype("int8") + 2 * (y - h / 2 >= 0).astype("int8")


def spatial(probability):
    """17 values per lesion type: totals, quadrants, upper/lower halves and quadrant tallies."""
    h, w = probability.shape[1:]
    grid = _quadrant(np.arange(w)[None, :], np.arange(h)[:, None], w, h)
    out = []
    for m in probability >= 0.5:
        n, areas, centre = _components(m)
        count = np.bincount(_quadrant(centre[:, 0], centre[:, 1], w, h), minlength=4)
        area = np.bincount(grid[m], minlength=4)
        out += [np.log1p(n), np.log1p(areas.sum() / (h * w) * 1e6)]
        for i in range(4):
            out += [np.log1p(count[i]), np.log1p(area[i] / (h * w) * 1e6)]
        for c, a in zip(count.reshape(2, 2).sum(1), area.reshape(2, 2).sum(1)):
            out += [np.log1p(c), np.log1p(a / (h * w) * 1e6)]
        out += [int((count >= t).sum()) for t in MIN_COUNTS]
    return np.asarray(out, dtype=float)


def lesion_features(logits, landmarks=None):
    """`logits`: (channels, height, width) with MA, HE, EX and SE first."""
    p = 1 / (1 + np.exp(-np.clip(logits[:4], -30, 30)))
    return np.r_[basic(p, landmarks), spatial(p)]
