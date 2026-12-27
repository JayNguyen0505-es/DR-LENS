"""Frozen severity scores (float32, batch size 1, no test-time augmentation)."""
import argparse

import pandas as pd
import torch

from .data import Images, loader
from .networks import SETTINGS, load_checkpoint


@torch.inference_mode()
def scores(net, name, frame, device, workers=2):
    data = Images(frame, SETTINGS[name]["size"], SETTINGS[name]["clahe"])
    out = []
    for x, _, _ in loader(data, workers=workers):
        value = net(x.to(device)).float().flatten()
        if not torch.isfinite(value).all():
            raise FloatingPointError("Non-finite score")
        out.extend(value.cpu().tolist())
    return out


@torch.inference_mode()
def embeddings(net, frame, device, workers=2):
    """Penultimate-layer embedding of ConvNeXt-V2, used by the linear probes."""
    data = Images(frame, SETTINGS["convnextv2"]["size"])
    return torch.cat([net.forward_head(net.forward_features(x.to(device)), pre_logits=True).float().cpu()
                      for x, _, _ in loader(data, workers=workers)]).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=sorted(SETTINGS), required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True, help="CSV with id, path and, optionally, grade")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Full float32 arithmetic, as in the paper.
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    frame = pd.read_csv(a.manifest, dtype={"id": str})
    net = load_checkpoint(a.model, a.checkpoint, device)
    frame["score"] = scores(net, a.model, frame, device)
    frame.drop(columns="path").to_csv(a.output, index=False)


if __name__ == "__main__":
    main()
