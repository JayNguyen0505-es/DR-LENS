"""Pixel AUPR of a lesion model for every source and annotated lesion type of a manifest."""
import argparse

import cv2
import numpy as np
import torch

from .common import HEADS, read, rgb, truth
from .metrics import aupr, logit_histogram
from .model import load_ensemble, predict_ensemble


def evaluate(nets, rows, device):
    pooled = {}
    for row in rows:
        image = rgb(row["path"])
        masks = truth(row, image.shape[:2])
        z = predict_ensemble(nets, image, device)
        for c, head in enumerate(HEADS):
            if not row["available"][c]:
                continue
            y = cv2.resize(masks[c], (z.shape[2], z.shape[1]), interpolation=cv2.INTER_NEAREST) > 0
            key = f"{row['source']}/{head}"
            pooled[key] = pooled.get(key, 0) + logit_histogram(z[c].ravel(), y.ravel())
    return {k: aupr(h) for k, h in sorted(pooled.items())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoints", nargs="+", required=True)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Full float32 arithmetic, as in the paper.
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    result = evaluate(load_ensemble(a.checkpoints, device), read(a.manifest), device)
    for key, value in result.items():
        print(f"{key:<20} AUPR {value:.4f}")
    print(f"mean {np.nanmean(list(result.values())):.4f}")


if __name__ == "__main__":
    main()
