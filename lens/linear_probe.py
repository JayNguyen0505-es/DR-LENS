"""Linear-probe baseline: ridge regression on the frozen image embedding."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .metrics import decode
from .protocol import inner_folds
from .thresholds import refit_cuts

ALPHAS = np.asarray([0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0])


def _scale(train, other):
    scalers = [StandardScaler().fit(b) for b in train]
    return (np.concatenate([s.transform(b) for s, b in zip(scalers, train)], axis=1),
            np.concatenate([s.transform(b) for s, b in zip(scalers, other)], axis=1))


def fit_predict(train_blocks, test_blocks, y, groups, classes):
    """`train_blocks`: [embedding] or [embedding, basic lesion features]; each block is scaled separately."""
    y = np.asarray(y, dtype=float)
    train_blocks = [np.asarray(b, dtype=float) for b in train_blocks]
    test_blocks = [np.asarray(b, dtype=float) for b in test_blocks]
    oof = np.full((len(y), len(ALPHAS)), np.nan)
    errors = []
    for tr, va in inner_folds(y, groups):
        a, b = _scale([m[tr] for m in train_blocks], [m[va] for m in train_blocks])
        model = Ridge(alpha=ALPHAS, solver="svd").fit(a, np.repeat(y[tr][:, None], len(ALPHAS), axis=1))
        oof[va] = model.predict(b)
        errors.append(np.mean((oof[va] - y[va, None]) ** 2, axis=0))
    best = int(np.argmin(np.mean(errors, axis=0)))
    cuts = refit_cuts(y, oof[:, best], classes)
    a, b = _scale(train_blocks, test_blocks)
    return decode(Ridge(alpha=float(ALPHAS[best]), solver="svd").fit(a, y).predict(b), cuts)
