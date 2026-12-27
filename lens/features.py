"""Feature sets, their lesion types and the training-image inputs of the heads."""
import numpy as np

LESIONS = ("MA", "HE", "EX", "SE")
BASIC = ["MA_log_count", "HE_log_count", "MA_area", "HE_area", "HE_log_sup", "HE_log_inf",
         "EX_present", "SE_present", "MA_max", "HE_max"]
_SUFFIXES = (["log_count", "log_area_ppm"]
             + [f"log_q{i}_{k}" for i in range(4) for k in ("count", "area_ppm")]
             + [f"log_h{i}_{k}" for i in range(2) for k in ("count", "area_ppm")]
             + [f"quadrants_ge{t}" for t in (1, 4, 20)])
SPATIAL = [f"{h}_{s}" for h in LESIONS for s in _SUFFIXES]

BASIC_TYPES = np.array([0, 1, 0, 1, 1, 1, 2, 3, 0, 1])
ALL_TYPES = np.r_[BASIC_TYPES, np.repeat(np.arange(4), 17)]


def split(lesions):
    """Accept 10 basic + 68 spatial features per image."""
    lesions = np.asarray(lesions, dtype=float)
    if lesions.ndim != 2 or lesions.shape[1] != 78:
        raise ValueError("Expected an (n, 78) array: 10 basic features followed by 68 spatial features")
    return lesions


def select(lesions, family):
    return lesions[:, :10] if family == "basic" else lesions


def types(family):
    return BASIC_TYPES if family == "basic" else ALL_TYPES
