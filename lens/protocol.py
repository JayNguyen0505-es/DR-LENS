"""Group-disjoint folds and label budgets."""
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


def outer_folds(y, groups, repeats=20, folds=5, seed=2026121700):
    """Repeated outer cross-validation, stratified by grade and disjoint by group."""
    out = []
    for r in range(repeats):
        split = StratifiedGroupKFold(folds, shuffle=True, random_state=seed + r)
        out.append([(tr, va) for tr, va in split.split(np.zeros(len(y)), y, groups)])
    return out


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
