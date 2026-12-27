"""Merged, split and reversed pairs between two protocols that graded the same images.

Input: a CSV with one row per image and one column per protocol.
"""
import argparse

import pandas as pd

from lens.order import pair_types


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grades", required=True)
    p.add_argument("--source", default="icdr")
    p.add_argument("--target", default="canadian")
    a = p.parse_args()
    f = pd.read_csv(a.grades).dropna(subset=[a.source, a.target])
    for k, v in pair_types(f[a.source], f[a.target]).items():
        print(f"{k:<18} {v:.1f}" if isinstance(v, float) else f"{k:<18} {v}")


if __name__ == "__main__":
    main()
