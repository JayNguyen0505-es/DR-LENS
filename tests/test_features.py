import numpy as np

from lens.features import BASIC, SPATIAL
from ms_lesion.features import lesion_features


def test_feature_values():
    z = np.full((6, 96, 144), -10.0, dtype=np.float32)
    z[1, 10:14, 10:14] = 5.0     # one hemorrhage in the upper left quadrant
    z[1, 80:84, 100:104] = 5.0   # one in the lower right quadrant
    values = lesion_features(z)
    assert values.shape == (78,) and len(BASIC + SPATIAL) == 78
    f = dict(zip(BASIC + SPATIAL, values))
    assert np.isclose(f["HE_log_count"], np.log1p(2))
    assert np.isclose(f["HE_log_sup"], np.log1p(1)) and np.isclose(f["HE_log_inf"], np.log1p(1))
    assert f["HE_quadrants_ge1"] == 2 and f["MA_log_count"] == 0


def test_halves_follow_the_disc_fovea_line():
    z = np.full((6, 96, 144), -10.0, dtype=np.float32)
    z[1, 52:56, 100:104] = 5.0
    marks = dict(disc=np.array([0.2, 0.3]), axis=np.array([0.5, 0.4]))
    f = dict(zip(BASIC, lesion_features(z, marks)[:10]))
    assert f["HE_log_sup"] > 0 and f["HE_log_inf"] == 0
