import numpy as np
import pytest

from examples.demo import synthetic
from lens import LENS, qwk
from lens.dependence import score_bins
from lens.order import pair_types
from lens.protocol import draw_budget, inner_folds, outer_folds
from lens.rules import grades
from lens.safe import guard
from lens.stats import holm
from lens.thresholds import source_anchor


@pytest.fixture(scope="module")
def fitted():
    return LENS(classes=5).fit(*synthetic(80, seed=0))


def test_lesion_evidence_helps(fitted):
    score, lesions, y = synthetic(600, seed=1)
    p = fitted.predict(score, lesions)
    assert fitted.diagnosis["outcome"] == "definition shift"
    assert qwk(y, p["no_guard"]) > qwk(y, p["threshold"]) + 0.05


def test_probabilities_sum_to_one(fitted):
    score, lesions, _ = synthetic(50, seed=2)
    assert np.allclose(fitted.predict_proba(score, lesions).sum(1), 1)


def test_few_labels_return_threshold_refitting():
    score, lesions, y = synthetic(40, seed=3)
    p = LENS(classes=5).fit(score, lesions, y).predict(score, lesions)
    assert np.array_equal(p["no_guard"], p["threshold"]) and np.array_equal(p["lens"], p["threshold"])


def test_dependence_test_does_not_change_the_grades(monkeypatch):
    data, new = synthetic(80, seed=0), synthetic(200, seed=4)[:2]
    first = LENS(classes=5).fit(*data).predict(*new)["lens"]
    monkeypatch.setattr("lens.adapter.permutation_test", lambda *a, **k: 1.0)
    assert np.array_equal(first, LENS(classes=5).fit(*data).predict(*new)["lens"])


def test_guard_bounds():
    a, h = np.meshgrid(np.arange(5), np.arange(5))
    g = guard(a, h, 5)
    assert np.all(abs(g - h) <= 1) and np.all(g[h >= 3] >= h[h >= 3])


def test_source_anchor():
    assert np.allclose(source_anchor([0.6, 1.7, 2.3, 3.4], 5), [0.6, 1.7, 2.3, 3.4])
    assert np.allclose(source_anchor([0.6, 1.7, 2.3, 3.4], 4), [0.6, 2.0, 3.4])


def test_folds_and_budgets_respect_groups():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(100), 2)
    y = rng.integers(0, 5, 200)
    for scheme in ("stratified", "relabelled", "random", "balanced"):
        folds = outer_folds(y, groups, scheme, repeats=1)[0]
        assert np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(200))
        assert all(not set(groups[t]) & set(groups[v]) for t, v in folds)
    for train, _ in folds:
        chosen = draw_budget(train, groups, 80, 0, 0)
        assert len(chosen) == 80 and set(chosen) <= set(train)
        assert np.all(np.bincount(groups[chosen])[np.unique(groups[chosen])] == 2)
        for a, b in inner_folds(y[chosen], groups[chosen]):
            assert not set(groups[chosen][a]) & set(groups[chosen][b])


def test_score_bins_merge_the_last_incomplete_bin():
    assert np.bincount(score_bins(np.arange(19.0), np.arange(19))).tolist() == [8, 11]


def test_mask_rules():
    empty = np.zeros((100, 100), np.uint8)
    masks = dict(MA=empty, HE=empty.copy(), EX=empty, SE=empty, IRMA=None, NV=None)
    assert grades(masks) == dict(icdr=0, canadian=0, messidor=0)
    for x in range(5, 45, 10):
        masks["HE"][10:13, x:x + 3] = 1
    assert grades(masks) == dict(icdr=2, canadian=2, messidor=2)


def test_pair_types():
    r = pair_types([0, 1, 1, 2], [0, 0, 1, 0])
    assert (r["merged"], r["split"], r["reversed"]) == (3, 1, 1)


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
