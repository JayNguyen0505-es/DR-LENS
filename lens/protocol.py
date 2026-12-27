"""Group-disjoint folds and label budgets."""
import warnings

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold


def inner_folds(y, groups, n_folds=3):
    """Stratified inner folds that never split a group; plain folds when a grade is too rare."""
    n = min(n_folds, len(np.unique(groups)))
    if n < 2:
        raise ValueError("LENS needs labelled images from at least two groups")
    smallest = np.unique(y, return_counts=True)[1].min()
    zeros = np.zeros(len(y))
    if len(np.unique(groups)) < len(groups):
        splitter = (StratifiedGroupKFold(n, shuffle=True, random_state=42) if smallest >= n else GroupKFold(n))
        return list(splitter.split(zeros, y, groups))
    splitter = (StratifiedKFold if smallest >= n else KFold)(n, shuffle=True, random_state=42)
    return list(splitter.split(zeros, y))


def outer_folds(y, groups, scheme="stratified", repeats=20, folds=5):
    """Repeated outer cross-validation, always disjoint by group. The schemes reproduce the paper:

    stratified : stratified by grade (MAPLES-DR)
    relabelled : stratified by grade and grouped (controlled relabelling)
    random     : groups in random order, without labels (Messidor-2, DDR, IDRiD)
    balanced   : groups dealt out by size, without labels (MESSIDOR count rule)
    """
    y, groups = np.asarray(y), np.asarray(groups)
    unique = np.unique(groups)
    everything = np.arange(len(y))
    out = []
    for r in range(repeats):
        if scheme == "stratified":
            if len(unique) < len(groups):
                splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=4200 + r)
            else:
                splitter = StratifiedKFold(folds, shuffle=True, random_state=4200 + r)
            valid = [va for _, va in _quiet_split(splitter, y, groups)]
        elif scheme == "relabelled":
            splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=2026121700 + r)
            valid = [va for _, va in _quiet_split(splitter, y, groups)]
        elif scheme == "random":
            chunks = np.array_split(np.random.default_rng(4200 + r).permutation(unique), folds)
            valid = [np.flatnonzero(np.isin(groups, c)) for c in chunks]
        elif scheme == "balanced":
            valid = _balanced(groups, unique, folds, np.random.default_rng(2026121900 + r))
        else:
            raise ValueError(f"Unknown scheme {scheme!r}")
        out.append([(np.setdiff1d(everything, va), va) for va in valid])
    return out


def _quiet_split(splitter, y, groups):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a grade with fewer images than folds
        return list(splitter.split(np.zeros(len(y)), y, groups))


def _balanced(groups, unique, folds, rng):
    blocks = {g: np.flatnonzero(groups == g) for g in unique}
    order = sorted(rng.permutation(unique), key=lambda g: -len(blocks[g]))
    bins, sizes = [[] for _ in range(folds)], np.zeros(folds, int)
    for g in order:
        k = int(np.argmin(sizes))
        bins[k].extend(blocks[g])
        sizes[k] += len(blocks[g])
    return [np.sort(bins[k]) for k in rng.permutation(folds)]


def draw_budget(train, groups, budget, repeat, fold):
    """Add whole groups in random order, blind to the labels, until the budget is filled."""
    train = np.asarray(train)
    if budget == "full":
        return train
    if len(train) < budget:
        return None
    chosen = []
    rng = np.random.default_rng(12000 + 100 * repeat + fold)
    for group in rng.permutation(np.unique(groups[train])):
        block = train[groups[train] == group]
        if len(chosen) + len(block) <= budget:
            chosen.extend(block.tolist())
        if len(chosen) == budget:
            break
    if len(chosen) != budget:
        raise ValueError("The groups cannot fill this budget exactly")
    return np.sort(chosen)
