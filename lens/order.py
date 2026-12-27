"""Pairwise effect of a protocol change: merged, split and reversed pairs."""
import numpy as np


def pair_types(source, target):
    """Compare the order of every image pair under two sets of grades of the same images.

    merged   : ordered by the source protocol, tied under the target protocol
    split    : ordered by the target protocol, tied under the source protocol
    reversed : ordered by both, in opposite directions
    """
    source, target = np.asarray(source, int), np.asarray(target, int)
    i, j = np.triu_indices(len(source), 1)
    a, b = np.sign(source[i] - source[j]), np.sign(target[i] - target[j])
    by_source, by_target = int((a != 0).sum()), int((b != 0).sum())
    merged, split, flipped = int(((a != 0) & (b == 0)).sum()), int(((a == 0) & (b != 0)).sum()), int((a * b < 0).sum())
    return dict(
        ordered_by_source=by_source, ordered_by_target=by_target, merged=merged, split=split, reversed=flipped,
        merged_pct=100 * merged / by_source if by_source else float("nan"),
        split_pct=100 * split / by_target if by_target else float("nan"),
        reversed_pct=100 * flipped / by_target if by_target else float("nan"),
    )
