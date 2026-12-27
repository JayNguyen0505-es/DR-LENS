"""Lesion-dependence test: conditional permutation of the lesion rows within score bins.

`_permute_within_groups` is adapted from statlab/permute (BSD-3-Clause, see third_party/).
"""
import numpy as np

from .candidates import fit_raw
from .config import PERMUTATIONS, SCORE_BIN


def score_bins(s, ids):
    """Bins of `SCORE_BIN` consecutive scores; an incomplete last bin joins the previous one."""
    order = np.lexsort((np.arange(len(s)), np.asarray(ids, dtype=str), np.asarray(s)))
    blocks = [order[i:i + SCORE_BIN] for i in range(0, len(s), SCORE_BIN)]
    if len(blocks) > 1 and len(blocks[-1]) < SCORE_BIN:
        blocks[-2] = np.r_[blocks[-2], blocks[-1]]
        blocks.pop()
    bins = np.empty(len(s), dtype="int64")
    for j, block in enumerate(blocks):
        bins[block] = j
    return bins


def _permute_within_groups(x, group, rng):
    permuted = np.asarray(x).copy()
    for g in np.unique(group):
        member = group == g
        permuted[member] = rng.permutation(permuted[member])
    return permuted


def permutation_test(s, x, y, ids, anchor, spec, full_loss, seed=42, permutations=PERMUTATIONS):
    """p-value for the gain in penalised loss of the lesion head over its score-only restriction."""
    null_loss = fit_raw(s, x, y, anchor, spec, score_only=True)["loss"]
    observed = float(null_loss - full_loss)
    bins = score_bins(s, ids)
    exceed = 0
    for b in range(permutations):
        rng = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(b,)))
        rows = _permute_within_groups(np.arange(len(s)), bins, rng)
        exceed += float(null_loss - fit_raw(s, x[rows], y, anchor, spec)["loss"]) >= observed
    return (1 + exceed) / (permutations + 1)
