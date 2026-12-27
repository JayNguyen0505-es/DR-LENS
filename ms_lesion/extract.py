"""Lesion features of every photograph in a manifest, from the three-seed MS-Lesion ensemble."""
import argparse

import numpy as np
import pandas as pd
import torch

from .common import rgb
from .features import lesion_features
from .landmarks import estimate
from .model import load_ensemble, predict_ensemble


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="CSV with id and path")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--output", required=True, help=".npz with ids and lesions")
    p.add_argument("--disc-fovea-halves", action="store_true",
                   help="split the hemorrhage counts at the estimated disc-fovea line (used for MAPLES-DR)")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Full float32 arithmetic, as in the paper.
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    frame = pd.read_csv(a.manifest, dtype={"id": str})
    nets = load_ensemble(a.checkpoints, device)
    rows = []
    for path in frame.path:
        image = rgb(path)
        landmarks = estimate(image) if a.disc_fovea_halves else None
        rows.append(lesion_features(predict_ensemble(nets, image, device), landmarks))
    np.savez_compressed(a.output, ids=frame.id.to_numpy(str), lesions=np.asarray(rows))


if __name__ == "__main__":
    main()
