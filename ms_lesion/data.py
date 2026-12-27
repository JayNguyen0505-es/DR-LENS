"""Source-balanced training crops.

The manifest is a JSON list. Each row has: source, id, path, group, split ("train" or "val"),
masks (dict lesion -> mask file) and available (six booleans, in the order of HEADS).
Rows of source "aptos_negative" are healthy photographs that serve as weak negatives.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .common import CONFIG, HEADS, TRAIN_FRAME, read, rgb, truth

BITS = np.array([1 << i for i in range(len(HEADS))], np.uint8)


def cache_files(folder, row):
    stem = f"{row['source']}__{row['id']}".replace("/", "_")
    return Path(folder) / f"{stem}_rgb.png", Path(folder) / f"{stem}_mask.png"


def build_cache(manifest, folder):
    """Store resized photographs and bit-coded masks once."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    for row in manifest:
        image_file, mask_file = cache_files(folder, row)
        if row["split"] != "train" or row["source"] == "aptos_negative" or mask_file.exists():
            continue
        a = rgb(row["path"])
        code = np.zeros(a.shape[:2], np.uint8)
        for bit, m in zip(BITS, truth(row, a.shape[:2])):
            code[m > 0] |= bit
        cv2.imwrite(str(image_file), cv2.cvtColor(cv2.resize(a, TRAIN_FRAME, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_file), cv2.resize(code, TRAIN_FRAME, interpolation=cv2.INTER_NEAREST))


class Crops(Dataset):
    def __init__(self, manifest, cache, seed):
        self.cache, self.seed = cache, seed
        self.by_source, self.negatives = {}, []
        for row in read(manifest):
            if row["split"] != "train":
                continue
            if row["source"] == "aptos_negative":
                self.negatives.append(row)
            else:
                self.by_source.setdefault(row["source"], []).append(row)
        self.sources = sorted(self.by_source)

    def __len__(self):
        return CONFIG["updates"] * CONFIG["batch"]

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        c = CONFIG["crop"]
        negative = bool(self.negatives) and np.random.default_rng([self.seed, i, 3]).random() < CONFIG["negative_fraction"]
        if negative:
            row = self.negatives[int(rng.integers(len(self.negatives)))]
            a = rgb(row["path"])
            m = np.zeros(a.shape[:2], np.uint8)
        else:
            pool = self.by_source[self.sources[int(rng.integers(len(self.sources)))]]
            row = pool[int(rng.integers(len(pool)))]
            image_file, mask_file = cache_files(self.cache, row)
            a, m = rgb(image_file), cv2.imread(str(mask_file), 0)
        s = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        if negative:
            # Bring the retinal field of the negatives to the scale of the lesion sources.
            field = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) > 20
            ys, xs = np.nonzero(field)
            diameter = float(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)) if len(xs) else float(max(a.shape[:2]))
            scale = 1146.0 * s / diameter
        else:
            scale = s / 2.0
        h, w = m.shape
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        image = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
        y0, x0 = int(rng.integers(0, max(nh - c, 0) + 1)), int(rng.integers(0, max(nw - c, 0) + 1))
        shift = np.float32([[1, 0, -x0], [0, 1, -y0]])

        def cut(v):
            return cv2.warpAffine(v, shift, (c, c), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        image, m = cut(image).astype(np.float32) / 255.0, cut(m)
        valid = cut(np.ones((nh, nw), np.uint8)).astype(np.float32)
        k = int(rng.integers(4))
        image, m, valid = np.rot90(image, k), np.rot90(m, k), np.rot90(valid, k)
        if rng.random() < 0.5:
            image, m, valid = image[:, ::-1], m[:, ::-1], valid[:, ::-1]
        if not negative and rng.random() < 0.5:
            image, m, valid = image[::-1], m[::-1], valid[::-1]
        y = ((m[..., None] & BITS) > 0).astype(np.float32)

        def tensor(v):
            return torch.from_numpy(np.ascontiguousarray(v.transpose(2, 0, 1) if v.ndim == 3 else v[None]))

        return tensor(image), tensor(y), tensor(valid), torch.tensor(row["available"], dtype=torch.float32)
