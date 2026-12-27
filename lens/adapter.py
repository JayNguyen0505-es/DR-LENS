"""The LENS adapter: fit on a few labelled target images, then grade new images."""
import numpy as np

from . import candidates as C
from . import features
from .config import (BLEND_WEIGHTS, INNER_FOLDS, LABEL_FLOOR, MIN_GRADE_CHANGE, SHIFT_P,
                     SOURCE_CUTS, THRESHOLD_MOVE)
from .dependence import permutation_test
from .metrics import decode, qwk, soft_probabilities
from .safe import guard
from .selection import best_index, one_standard_error
from .thresholds import refit_cuts, source_anchor
from .protocol import inner_folds


class LENS:
    """Few-shot adaptation of a frozen severity score to a new grading protocol.

    Parameters
    ----------
    classes : number of target grades (4 or 5 in the paper).
    source_cuts : cut-points of the frozen grader on its source labels.
    seed : root seed of the permutation test.

    Use it from 80 labelled images; with fewer, `predict` returns threshold refitting.
    After `fit`, `predict` returns the grades of LENS (`lens`), of threshold refitting and of the ablations.
    `diagnosis` holds the outcome of the lesion-dependence test, which does not affect the grades.
    """

    def __init__(self, classes=5, source_cuts=SOURCE_CUTS["convnextv2"], seed=42):
        self.classes = classes
        self.anchor = source_anchor(source_cuts, classes)
        self.seed = seed

    def fit(self, score, lesions, y, groups=None, ids=None, reference=None):
        """`reference` is an optional (score, lesions) pair of unlabelled images from the same site.

        It is used only to measure how many grades the lesion coefficients change.
        """
        s = np.asarray(score, dtype=float)
        x = features.split(lesions)
        y = np.asarray(y).astype(int)
        n = len(y)
        groups = np.arange(n) if groups is None else np.asarray(groups)
        ids = np.arange(n).astype(str) if ids is None else np.asarray(ids)
        ref_s, ref_x = (s, x) if reference is None else (np.asarray(reference[0], float), features.split(reference[1]))

        folds = inner_folds(y, groups, INNER_FOLDS)
        specs = C.candidates()
        oof = np.full((len(specs), n), -1, dtype="int8")
        fold_models = []
        for tr, va in folds:
            oof[0, va] = decode(s[va], refit_cuts(y[tr], s[tr], self.classes))
            models = {}
            for j, spec in enumerate(specs[1:], 1):
                h = models[spec] = C.fit(s[tr], x[tr], y[tr], self.anchor, spec)
                oof[j, va] = C.predict(s[va], x[va], h, spec)
            fold_models.append(models)
        charges = np.asarray([C.charge(sp, n) for sp in specs])
        inner = np.asarray([qwk(y, row) for row in oof])

        self.cuts = refit_cuts(y, s, self.classes)
        fitted = {}

        def outer(spec):
            if spec not in fitted:
                fitted[spec] = C.fit(s, x, y, self.anchor, spec)
            return fitted[spec]

        # Best specification of each head on the pooled inner predictions.
        self.heads = {}
        for name in C.HEADS:
            members = [j for j, sp in enumerate(specs) if C.head_name(sp) == name]
            scores = inner[members]
            k = best_index(scores) if name == "corn" else int(np.argmax(scores))
            spec = specs[members[k]]
            self.heads[name] = (spec, outer(spec))

        # Ablation `one_rule`: a single candidate chosen by inner cross-validation.
        spec = specs[one_standard_error(y, oof, groups, charges)]
        self.selected = (spec, None if spec == C.THRESHOLD else outer(spec))

        # Lesion-dependence test on the best source-anchored or CORN head.
        members = [j for j, sp in enumerate(specs) if sp[0] in ("anchored", "corn")]
        utility = inner[members] - charges[members]
        k = best_index(utility)
        spec = specs[members[k]]
        h = outer(spec)
        p_value = permutation_test(s, x, y, ids, self.anchor, spec, h["loss"], self.seed)
        change = float(np.mean(C.predict(ref_s, ref_x, h, spec) != C.predict(ref_s, ref_x, C.without_lesions(h), spec)))
        useful = bool(utility[k] + 1e-12 >= inner[0])
        if p_value < SHIFT_P and useful and change + 1e-12 >= MIN_GRADE_CHANGE:
            outcome = "definition shift"
        elif np.max(np.abs(self.cuts - self.anchor)) > THRESHOLD_MOVE:
            outcome = "threshold shift"
        else:
            outcome = "compatible"
        self.diagnosis = dict(outcome=outcome, p_value=p_value, grade_change=change, useful=useful, head=spec,
                              lesion_mass=dict(zip(features.LESIONS, C.lesion_mass(h, spec).tolist())))

        # LENS: mean of the four heads, blended with the score.
        self.weight, self.blend_cuts = 0.0, self.cuts
        if n >= LABEL_FLOOR:
            blended = np.empty((len(BLEND_WEIGHTS), n), dtype="int8")
            blended[0] = oof[0]
            for (tr, va), models in zip(folds, fold_models):
                chosen = [(sp, models[sp]) for sp, _ in self.heads.values()]
                e_tr, e_va = self._mean_grade(s[tr], x[tr], chosen), self._mean_grade(s[va], x[va], chosen)
                for row, w in enumerate(BLEND_WEIGHTS[1:], 1):
                    cuts = refit_cuts(y[tr], w * e_tr + (1 - w) * s[tr], self.classes)
                    blended[row, va] = decode(w * e_va + (1 - w) * s[va], cuts)
            self.weight = BLEND_WEIGHTS[best_index([qwk(y, row) for row in blended])]
            if self.weight > 0:
                self.blend_cuts = refit_cuts(y, self._blend(s, x), self.classes)
        return self

    def _mean_grade(self, s, x, chosen):
        p = np.average(np.asarray([C.probabilities(s, x, h, sp) for sp, h in chosen]), axis=0)
        return p @ np.arange(self.classes)

    def _blend(self, s, x):
        if self.weight == 0:
            return s
        e = self._mean_grade(s, x, list(self.heads.values()))
        return e if self.weight == 1 else self.weight * e + (1 - self.weight) * s

    def predict(self, score, lesions):
        s = np.asarray(score, dtype=float)
        x = features.split(lesions)
        threshold = decode(s, self.cuts)
        spec, h = self.selected
        blended = decode(self._blend(s, x), self.blend_cuts)
        out = dict(source=decode(s, self.anchor), threshold=threshold)
        for name, (sp, model) in self.heads.items():
            out[name] = C.predict(s, x, model, sp)
        out["one_rule"] = threshold if h is None else C.predict(s, x, h, spec)
        out["no_guard"] = blended
        out["lens"] = guard(blended, threshold, self.classes)
        return out

    def predict_proba(self, score, lesions):
        """Soft class probabilities of the blended score around its decoded cut-points."""
        return soft_probabilities(self._blend(np.asarray(score, float), features.split(lesions)), self.blend_cuts)
