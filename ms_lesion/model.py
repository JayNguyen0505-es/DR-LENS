"""UPerNet with a ConvNeXt-S encoder and six lesion outputs; the loss covers annotated lesions only."""
import copy

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import CONFIG, FRAME, HEADS


class LesionNet(nn.Module):
    """RGB in [0, 1] in, logits out."""

    def __init__(self, pretrained=False, classes=len(HEADS)):
        super().__init__()
        self.net = smp.UPerNet(encoder_name=CONFIG["encoder"], encoder_weights="imagenet" if pretrained else None,
                               in_channels=3, classes=classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        h, w = x.shape[-2:]
        x = (x - self.mean) / self.std
        ph, pw = (-h) % 32, (-w) % 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return self.net(x)[..., :h, :w]


def masked_loss(z, y, valid, available):
    """Dice plus cross-entropy over valid pixels of the lesion types that the source annotates."""
    valid = valid * available[:, :, None, None]
    p, target = torch.sigmoid(z) * valid, y * valid
    inter = (p * target).sum((0, 2, 3))
    size = p.sum((0, 2, 3)) + target.sum((0, 2, 3))
    present = target.sum((0, 2, 3)) > 0
    d = 1 - (2 * inter + 1) / (size + 1)
    dice = d[present].mean() if present.any() else d.sum() * 0
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    return dice + (bce * valid).sum() / valid.expand_as(z).sum().clamp_min(1)


class EMA:
    def __init__(self, net, decay):
        self.model = copy.deepcopy(net).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, net):
        for a, b in zip(self.model.parameters(), net.parameters()):
            a.mul_(self.decay).add_(b, alpha=1 - self.decay)
        for a, b in zip(self.model.buffers(), net.buffers()):
            a.copy_(b)


@torch.no_grad()
def predict(net, image, device):
    """Logits (6, 960, 1440) of the whole photograph."""
    x = cv2.resize(image, FRAME, interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()[None].to(device) / 255.0
    return net(t).float()[0].cpu().numpy()


def load_ensemble(paths, device):
    nets = []
    for path in paths:
        net = LesionNet()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
        nets.append(net.to(device).eval())
    return nets


def predict_ensemble(nets, image, device):
    """Mean logits of the seeds."""
    z = None
    for net in nets:
        p = predict(net, image, device)
        z = p if z is None else z + p
    return z / len(nets)
