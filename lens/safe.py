"""The guard of LENS: bound every correction by the threshold-refitting grade."""
import numpy as np

from .config import FIRST_PROTECTED_GRADE


def guard(adapted, reference, classes, protected=FIRST_PROTECTED_GRADE):
    """Never lower a protected reference grade, and move any grade by at most one step."""
    a = np.asarray(adapted).astype(np.int16)
    h = np.asarray(reference).astype(np.int16)
    v = np.where(h >= protected, np.maximum(a, h), a)
    return np.clip(v, np.maximum(h - 1, 0), np.minimum(h + 1, classes - 1)).astype("int8")
