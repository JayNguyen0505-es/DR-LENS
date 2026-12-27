"""Repeated cross-validation of LENS on one target cohort.

Input: an .npz file with ids, y, score, lesions (n x 78) and, when available, groups.
"""
import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from lens import LENS
from lens.config import REPEATS, SOURCE_CUTS
from lens.protocol import draw_budget, outer_folds
from lens.safe import guard
from lens.stats import paired_bootstrap, summarise

VARIANTS = ["source", "threshold", "anchored78", "one_rule", "no_guard", "lens"]


def load(path):
    z = dict(np.load(path))
    z.setdefault("groups", z["ids"])
    return z


def unit(job):
    path, grader, classes, budget, r, f, train, valid = job
    d = load(path)
    ix = draw_budget(train, d["groups"], budget, r, f)
    if ix is None:
        return r, valid, None, None
    model = LENS(classes, SOURCE_CUTS[grader], seed=42 + 5 * r + f)
    model.fit(d["score"][ix], d["lesions"][ix], d["y"][ix], d["groups"][ix], d["ids"][ix],
              reference=(d["score"][train], d["lesions"][train]))
    return r, valid, model.predict(d["score"][valid], d["lesions"][valid]), model.diagnosis


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--classes", type=int, default=5)
    p.add_argument("--grader", choices=sorted(SOURCE_CUTS), default="convnextv2")
    p.add_argument("--budgets", nargs="+", default=["80", "full"])
    p.add_argument("--folds", choices=["stratified", "relabelled", "random", "balanced"], default="stratified",
                   help="fold scheme, see lens.protocol.outer_folds")
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", default="results")
    a = p.parse_args()
    d = load(a.data)
    folds = outer_folds(d["y"], d["groups"], a.folds, a.repeats)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    for text in a.budgets:
        budget = text if text == "full" else int(text)
        jobs = [(a.data, a.grader, a.classes, budget, r, f, tr, va)
                for r, rep in enumerate(folds) for f, (tr, va) in enumerate(rep)]
        pred = {v: np.full((a.repeats, len(d["y"])), -1, dtype="int8") for v in VARIANTS}
        outcomes = []
        with get_context("spawn").Pool(a.workers) as pool:
            for r, va, grades, diagnosis in pool.imap_unordered(unit, jobs):
                if grades is None:
                    raise SystemExit(f"An outer training fold holds fewer than {budget} images")
                for v in VARIANTS:
                    pred[v][r, va] = grades[v]
                outcomes.append(diagnosis["outcome"])
        assert all((m >= 0).all() for m in pred.values())
        assert np.array_equal(pred["lens"], guard(pred["no_guard"], pred["threshold"], a.classes))
        result = dict(budget=text, n=len(d["y"]),
                      outcomes={o: outcomes.count(o) for o in sorted(set(outcomes))},
                      metrics={v: summarise(d["y"], m) for v, m in pred.items()},
                      versus_threshold={v: paired_bootstrap(d["y"], pred[v], pred["threshold"], d["groups"])
                                        for v in ("one_rule", "no_guard", "lens")})
        stem = f"{Path(a.data).stem}_{a.grader}_{text}"
        (out / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
        np.savez_compressed(out / f"{stem}_predictions.npz", ids=d["ids"], y=d["y"], **pred)
        print(f"\n{stem}: outcomes {result['outcomes']}")
        for v in VARIANTS:
            m = result["metrics"][v]
            line = f"  {v:<11} QWK {m['qwk']:.4f}"
            if v in result["versus_threshold"]:
                c = result["versus_threshold"][v]
                line += f"  vs threshold {c['difference']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
            print(line)


if __name__ == "__main__":
    main()
