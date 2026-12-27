"""Source cut-points: exact coordinate search of the QWK on source calibration images."""
import argparse
import json

import numpy as np
import pandas as pd

from lens.metrics import decode, qwk
from lens.thresholds import coordinate_search, standard_cuts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", nargs="+", required=True, help="CSV files with id, grade and score; scores are averaged")
    p.add_argument("--output", default="cuts.json")
    a = p.parse_args()
    frames = [pd.read_csv(f, dtype={"id": str}) for f in a.scores]
    for f in frames[1:]:
        if not (f.id.equals(frames[0].id) and f.grade.equals(frames[0].grade)):
            raise ValueError("The score files must list the same images in the same order")
    y = frames[0].grade.to_numpy()
    score = np.mean([f.score.to_numpy(float) for f in frames], axis=0)
    cuts = coordinate_search(y, score, standard_cuts(5))
    with open(a.output, "w") as f:
        json.dump(dict(cuts=cuts.tolist(), source_qwk=qwk(y, decode(score, cuts))), f, indent=2)
    print(cuts.tolist())


if __name__ == "__main__":
    main()
