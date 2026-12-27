"""Image loading, preprocessing and augmentation for the severity graders.

Manifests are CSV files with the columns id, path, source and grade.
"""
import hashlib
import math

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

cv2.setNumThreads(1)
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def crop_field(image):
    """Remove the black border around the retinal field."""
    foreground = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) > 7
    rows, cols = np.flatnonzero(foreground.any(1)), np.flatnonzero(foreground.any(0))
    return image[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] if len(rows) else image


def clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def load(path, size, use_clahe=False, interpolation=cv2.INTER_AREA):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    image = crop_field(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if use_clahe:
        image = clahe(image)
    return cv2.resize(image, (size, size), interpolation=interpolation)


def to_tensor(image):
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD


def augment(image, rng):
    """Geometric, colour, blur, resolution and JPEG augmentation of one RGB image."""
    n = image.shape[0]
    matrix = cv2.getRotationMatrix2D((n / 2, n / 2), float(rng.uniform(-180, 180)), float(rng.uniform(0.9, 1.1)))
    matrix[:, 2] += rng.uniform(-0.03, 0.03, 2) * n
    image = cv2.warpAffine(image, matrix, (n, n), flags=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        image = image[:, ::-1]
    if rng.random() < 0.5:
        image = image[::-1]
    x = image.astype(np.float32) / 255
    grey = x.mean(2, keepdims=True)
    x = grey + rng.uniform(0.85, 1.15) * (x - grey)
    mean = x.mean((0, 1), keepdims=True)
    x = mean + rng.uniform(0.8, 1.2) * (x - mean)
    x = np.clip(x * rng.uniform(0.8, 1.2), 0, 1)
    if rng.random() < 0.25:
        x = x ** rng.uniform(0.8, 1.2)
    image = (x * 255).astype(np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] = ((hsv[:, :, 0].astype(int) + int(rng.uniform(-0.02, 0.02) * 180)) % 180).astype(np.uint8)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if rng.random() < 0.1:
        image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.1, 1.0)))
    if rng.random() < 0.15:
        small = max(1, int(n * rng.uniform(0.75, 1.0)))
        image = cv2.resize(cv2.resize(image, (small, small)), (n, n))
    if rng.random() < 0.15:
        quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 101))]
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), quality)
        if not ok:
            raise ValueError("JPEG augmentation failed")
        image = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return image


class Images(Dataset):
    """Items are (tensor, grade, row). Training items get an augmentation keyed to epoch and position."""

    def __init__(self, frame, size, use_clahe=False, training=False, seed=42):
        self.frame = frame.reset_index(drop=True)
        self.size, self.use_clahe, self.training, self.seed = size, use_clahe, training, seed

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, item):
        epoch = position = 0
        if isinstance(item, tuple):
            item, epoch, position = item
        row = self.frame.iloc[item]
        image = load(row.path, self.size, self.use_clahe)
        if self.training:
            key = hashlib.sha256(f"{self.seed}/{epoch}/{position}".encode()).digest()[:8]
            image = augment(image, np.random.default_rng(int.from_bytes(key, "little")))
        return to_tensor(image), int(row.get("grade", -1)), int(item)


class BalancedSampler(Sampler):
    """Every image once per epoch, plus as many weighted draws balanced over sources and grades."""

    def __init__(self, frame, seed=42):
        counts = frame.groupby(["source", "grade"]).size()
        sources = frame.source.unique()
        z = {s: sum(np.sqrt(v) for v in counts.loc[s]) for s in sources}
        self.weights = torch.tensor([1 / (len(z) * z[r.source] * math.sqrt(counts.loc[r.source, r.grade]))
                                     for r in frame.itertuples()], dtype=torch.double)
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return 2 * len(self.weights)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        n = len(self.weights)
        order = torch.cat([torch.randperm(n, generator=g),
                           torch.multinomial(self.weights, n, True, generator=g)])
        order = order[torch.randperm(len(order), generator=g)]
        return iter([(int(i), self.epoch, k) for k, i in enumerate(order)])


def loader(data, sampler=None, batch=1, workers=4):
    return DataLoader(data, batch_size=batch, sampler=sampler, num_workers=workers,
                      multiprocessing_context="spawn" if workers else None)
