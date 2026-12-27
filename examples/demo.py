"""Synthetic target whose top grades depend on hemorrhage counts that the source score cannot see."""
import numpy as np

from lens import LENS, qwk


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    severity = rng.uniform(0, 4, n)
    lesions = rng.normal(size=(n, 78))
    hemorrhage = rng.normal(size=n)
    lesions[:, 1] = hemorrhage                       # HE_log_count
    lesions[:, 10 + 17] = hemorrhage + rng.normal(scale=0.2, size=n)
    score = severity + rng.normal(scale=0.3, size=n)
    y = np.digitize(severity + 0.9 * hemorrhage, [0.6, 1.7, 2.3, 3.4])
    return score, lesions, y


def main():
    model = LENS(classes=5).fit(*synthetic(80, seed=0))
    score, lesions, y = synthetic(1000, seed=1)
    print("Lesion-dependence test:", model.diagnosis["outcome"], f"(p = {model.diagnosis['p_value']:.3f})")
    for name, grade in model.predict(score, lesions).items():
        if name in ("source", "threshold", "one_rule", "no_guard", "lens"):
            print(f"{name:<10} QWK {qwk(y, grade):.3f}")


if __name__ == "__main__":
    main()
