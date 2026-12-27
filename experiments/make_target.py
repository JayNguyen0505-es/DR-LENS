"""Join scores, lesion features and target grades into the .npz file that run_cv.py reads."""
import argparse

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grades", required=True, help="CSV with id, grade and, optionally, group (examination)")
    p.add_argument("--scores", nargs="+", required=True, help="one file for the single grader, two for the ensemble")
    p.add_argument("--lesions", required=True, help="output of ms_lesion.extract")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    g = pd.read_csv(a.grades, dtype={"id": str, "group": str})
    if g.id.duplicated().any():
        raise ValueError("Duplicate image ids")
    scores = [pd.read_csv(f, dtype={"id": str}).set_index("id").score.loc[g.id].to_numpy(float) for f in a.scores]
    z = np.load(a.lesions)
    row = {str(v): i for i, v in enumerate(z["ids"])}
    np.savez_compressed(a.output, ids=g.id.to_numpy(str), y=g.grade.to_numpy(int), score=np.mean(scores, axis=0),
                        lesions=z["lesions"][[row[i] for i in g.id]],
                        groups=(g.group if "group" in g else g.id).to_numpy(str))


if __name__ == "__main__":
    main()
