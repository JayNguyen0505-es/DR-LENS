"""Train the ConvNeXt-V2-base grader: Smooth-L1 on ICDR grades, EMA weights, source-only selection."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from lens.metrics import decode, qwk
from lens.thresholds import standard_cuts

from .data import BalancedSampler, Images, loader
from .networks import SETTINGS, create
from .predict import scores

LR, HEAD_LR, WEIGHT_DECAY = 1e-4, 3e-4, 0.05
BATCH, EFFECTIVE_BATCH = 4, 32
WARMUP, FLOOR_LR = 0.1, 1e-6
PATIENCE, MIN_EPOCHS = 5, 7
NAME = "convnextv2"


class EMA:
    def __init__(self, net):
        self.n = 0
        self.shadow = {k: v.detach().clone() for k, v in net.state_dict().items()}

    @torch.no_grad()
    def update(self, net):
        self.n += 1
        decay = min(0.999, (1 + self.n) / (10 + self.n))
        trained = set(dict(net.named_parameters()))
        for k, v in net.state_dict().items():
            if k in trained and v.is_floating_point():
                self.shadow[k].lerp_(v, 1 - decay)
            else:
                self.shadow[k].copy_(v)


def ranking(frame, score):
    """Mean QWK over the sources, then mean referable-DR AUC."""
    score = np.asarray(score)
    q, a = [], []
    for source in sorted(frame.source.unique()):
        take = (frame.source == source).to_numpy()
        y = frame.grade.to_numpy()[take]
        q.append(qwk(y, decode(score[take], standard_cuts(5))))
        if len(np.unique(y >= 2)) == 2:
            a.append(roc_auc_score(y >= 2, score[take]))
    return float(np.mean(q)), float(np.mean(a)) if a else -1.0


def parameter_groups(net):
    groups = {}
    for key, p in net.named_parameters():
        lr = HEAD_LR if key.startswith("head.") else LR
        decay = 0.0 if p.ndim <= 1 or key.endswith(".bias") else WEIGHT_DECAY
        groups.setdefault((lr, decay), dict(params=[], lr=lr, weight_decay=decay))["params"].append(p)
    return list(groups.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--select", required=True, help="source images used only for checkpoint selection")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=11)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    train = pd.read_csv(a.train, dtype={"id": str})
    select = pd.read_csv(a.select, dtype={"id": str})
    net = create(NAME, pretrained=True).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(parameter_groups(net), betas=(0.9, 0.999))
    sampler = BalancedSampler(train, a.seed)
    updates = math.ceil(len(sampler) / EFFECTIVE_BATCH) * a.epochs
    warm = max(1, int(updates * WARMUP))

    def factor(step, lr):
        if step < warm:
            return (step + 1) / warm
        f = min(1.0, (step - warm) / max(1, updates - warm))
        floor = min(lr, FLOOR_LR) / lr
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * f))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, [lambda u, lr=g["lr"]: factor(u, lr) for g in opt.param_groups])
    ema = EMA(net)
    data = Images(train, SETTINGS[NAME]["size"], SETTINGS[NAME]["clahe"], training=True, seed=a.seed)
    best, best_epoch, history = None, 0, []
    for epoch in range(a.epochs):
        sampler.epoch = epoch
        net.train()
        seen, total, group = 0, 0.0, 0
        for x, y, _ in loader(data, sampler, BATCH, a.workers):
            if group == 0:
                denominator = min(EFFECTIVE_BATCH, len(sampler) - seen)
            x = x.cuda().contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
            loss = torch.nn.functional.smooth_l1_loss(out.float().flatten(), y.cuda().float(), reduction="sum")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            (loss / denominator).backward()
            seen, group, total = seen + len(y), group + len(y), total + loss.item()
            if group == denominator:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                schedule.step()
                ema.update(net)
                opt.zero_grad(set_to_none=True)
                group = 0
        raw = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        row = dict(epoch=epoch + 1, loss=total / seen)
        for variant, state in (("raw", raw), ("ema", ema.shadow)):
            net.load_state_dict(state)
            net.eval()
            rank = ranking(select, scores(net, NAME, select, "cuda", a.workers))
            row[variant] = rank
            if best is None or rank > best:
                best, best_epoch = rank, epoch + 1
                torch.save(dict(state=net.state_dict(), epoch=epoch + 1, variant=variant), a.output / "best.pth")
        net.load_state_dict(raw)
        history.append(row)
        (a.output / "history.json").write_text(json.dumps(history, indent=2))
        print(row, flush=True)
        if epoch + 1 >= MIN_EPOCHS and epoch + 1 - best_epoch >= PATIENCE:
            break


if __name__ == "__main__":
    main()
