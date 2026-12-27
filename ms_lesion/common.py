"""Shared settings and file helpers of MS-Lesion."""
import json
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
HEADS = ("MA", "HE", "EX", "SE", "IRMA", "NV")
FRAME = (1440, 960)          # inference frame, width x height
TRAIN_FRAME = (2880, 1920)   # frame from which training crops are cut

CONFIG = dict(
    encoder="tu-convnext_small", arch="upernet", seeds=[0, 1, 2],
    updates=6000, batch=4, crop=960, negative_fraction=0.25,
    lr=1e-4, weight_decay=0.05, warmup=500, step_at=4000, lr_decay=0.3,
    ema_decay=0.999, selection_every=500,
)


def read(path):
    return json.loads(Path(path).read_text())


def rgb(path):
    a = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def truth(row, shape):
    """Six binary masks; lesions that were not annotated stay empty."""
    out = np.zeros((len(HEADS), *shape), np.uint8)
    for c, head in enumerate(HEADS):
        path = row["masks"].get(head)
        if not path:
            continue
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape != tuple(shape):
            raise ValueError(f"Mask {path} does not match the image size {shape}")
        out[c] = m > 0
    return out
