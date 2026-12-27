"""Zero-shot metrics of the single grader and of the two-network ensemble.

Input: a CSV with id, grade, convnextv2 and, for the ensemble, b7_cbam (raw scores).
"""
import argparse

import pandas as pd

from lens.config import SOURCE_CUTS
from lens.metrics import decode, report, soft_probabilities


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", required=True)
    f = pd.read_csv(p.parse_args().scores, dtype={"id": str})
    systems = {"convnextv2": f.convnextv2.to_numpy(float)}
    if "b7_cbam" in f:
        systems["ensemble"] = 0.5 * f.convnextv2.to_numpy(float) + 0.5 * f.b7_cbam.to_numpy(float)
    for name, score in systems.items():
        cuts = SOURCE_CUTS[name]
        r = report(f.grade.to_numpy(int), decode(score, cuts), soft_probabilities(score, cuts))
        print(f"{name:<11}" + "  ".join(f"{k} {v:.4f}" if k != "n" else f"n {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
