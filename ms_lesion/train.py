"""Train one seed of MS-Lesion. Checkpoints are selected on source validation images only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import CONFIG, read
from .data import Crops, build_cache
from .evaluate import evaluate
from .model import EMA, LesionNet, masked_loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows = read(a.manifest)
    build_cache(rows, a.cache)
    validation = [r for r in rows if r["split"] == "val"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    net = LesionNet(pretrained=True).cuda().to(memory_format=torch.channels_last)
    decay = [q for q in net.parameters() if q.ndim > 1]
    plain = [q for q in net.parameters() if q.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=CONFIG["weight_decay"]),
                             dict(params=plain, weight_decay=0.0)], lr=CONFIG["lr"])
    ema = EMA(net, CONFIG["ema_decay"])
    data = iter(DataLoader(Crops(a.manifest, a.cache, a.seed), batch_size=CONFIG["batch"], num_workers=a.workers))
    best, history = -1.0, []
    for step in range(CONFIG["updates"]):
        net.train()
        lr = CONFIG["lr"] * (CONFIG["lr_decay"] if step >= CONFIG["step_at"] else 1.0) * min(1.0, (step + 1) / CONFIG["warmup"])
        for group in opt.param_groups:
            group["lr"] = lr
        x, y, valid, available = [t.cuda() for t in next(data)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(x.contiguous(memory_format=torch.channels_last))
        loss = masked_loss(z.float(), y, valid, available)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema.update(net)
        if (step + 1) % CONFIG["selection_every"] == 0:
            result = evaluate([ema.model], validation, "cuda")
            score = float(np.nanmean(list(result.values())))
            history.append(dict(step=step + 1, loss=loss.item(), score=score, aupr=result))
            (a.output / "history.json").write_text(json.dumps(history, indent=2))
            if score > best:
                best = score
                torch.save(dict(state_dict=ema.model.state_dict(), step=step + 1, score=score), a.output / "best.pt")
            print(f"step {step + 1} loss {loss.item():.4f} source AUPR {score:.4f}", flush=True)


if __name__ == "__main__":
    main()
