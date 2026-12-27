"""Train the EfficientNet-B7 + CBAM grader on CLAHE images.

The paper uses two multi-source stages from a grader pretrained on source images:
  stage 1:  --resolution 600 --epochs 6  --batches 468 --lr 2e-5 --init <pretrained grader>
  stage 2:  --resolution 768 --epochs 10 --batches 732 --lr 1e-5 --init <stage 1 checkpoint>
Without --init the encoder starts from the public timm weights.
"""
import argparse
import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from scipy.optimize import minimize
from torch.utils.data import DataLoader, Dataset

from lens.metrics import decode, qwk

from .data import load
from .networks import B7CBAM

BATCH, ACCUMULATION = 8, 2


def transforms(size, training):
    norm = [A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()]
    if not training:
        return A.Compose([A.Resize(height=size, width=size), *norm])
    return A.Compose([
        A.RandomResizedCrop(size=(size, size), scale=(0.8, 1.0), p=1),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.12, p=0.6),
        A.RandomGamma(gamma_limit=(70, 140), p=0.35),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.Downscale(scale_range=(0.5, 1), p=0.3,
                    interpolation_pair={"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR}),
        A.ImageCompression(quality_range=(40, 95), p=0.25),
        *norm,
    ])


class Retina(Dataset):
    def __init__(self, frame, size, training=False):
        self.frame, self.size, self.training = frame.reset_index(drop=True), size, training
        self.transform = transforms(size, training)
        self.seeded = False

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        if self.training and not self.seeded:
            self.transform.set_random_seed(torch.initial_seed() % 2 ** 32)
            self.seeded = True
        row = self.frame.iloc[i]
        image = load(row.path, self.size, use_clahe=True, interpolation=cv2.INTER_LINEAR)
        return self.transform(image=image)["image"], int(row.grade)


def draw(frame, batches, rng):
    """Equal draws per source; within a source, inverse-square-root balancing of the grades."""
    sources = sorted(frame.source.unique())
    total, pieces = batches * BATCH, []
    for k, source in enumerate(sources):
        rows = frame.loc[frame.source == source]
        w = 1 / np.sqrt(rows.grade.map(rows.grade.value_counts()).to_numpy())
        n = (total + len(sources) - 1 - k) // len(sources)
        pieces.append(rows.iloc[rng.choice(len(rows), n, replace=True, p=w / w.sum())])
    return pd.concat(pieces).sample(frac=1, random_state=rng)


def forward(net, x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(x.cuda(non_blocking=True)).flatten().float()


@torch.inference_mode()
def validate(net, frame, size, workers):
    """Mean QWK over the sources with one shared set of refitted cut-points."""
    net.eval()
    data = DataLoader(Retina(frame, size), batch_size=BATCH, num_workers=workers)
    s = np.concatenate([forward(net, x).cpu().numpy() for x, _ in data])
    y = frame.grade.to_numpy()
    start = np.arange(4) + 0.5
    simplex = np.vstack([start, start + 0.16 * np.eye(4)])
    fit = minimize(lambda t: -qwk(y, decode(s, np.sort(t))), start, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "maxiter": 500})
    p = decode(s, np.sort(fit.x))
    return float(np.mean([qwk(y[m], p[m]) for m in [(frame.source == v).to_numpy() for v in sorted(frame.source.unique())]]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True)
    p.add_argument("--select", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init", help="state dict of an EfficientNet-B7 + CBAM grader")
    p.add_argument("--resolution", type=int, default=768)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batches", type=int, default=732, help="batches of 8 images per epoch")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    train = pd.read_csv(a.train, dtype={"id": str})
    select = pd.read_csv(a.select, dtype={"id": str})
    net = B7CBAM(pretrained=a.init is None)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    net = net.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * a.batches // ACCUMULATION, eta_min=1e-6)
    best, history = -np.inf, []
    for epoch in range(1, a.epochs + 1):
        net.train()
        data = DataLoader(Retina(draw(train, a.batches, rng), a.resolution, True), batch_size=BATCH,
                          num_workers=a.workers, drop_last=True)
        losses = []
        for step, (x, y) in enumerate(data, 1):
            loss = torch.nn.functional.smooth_l1_loss(forward(net, x), y.cuda().float())
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            (loss / ACCUMULATION).backward()
            losses.append(loss.item())
            if step % ACCUMULATION == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                schedule.step()
        score = validate(net, select, a.resolution, a.workers)
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), mean_source_qwk=score))
        if score > best:
            best = score
            torch.save(net.state_dict(), a.output / "best.pth")
        (a.output / "history.json").write_text(json.dumps(history, indent=2))
        print(history[-1], flush=True)


if __name__ == "__main__":
    main()
