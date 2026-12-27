"""ConvNeXt-V2-base and EfficientNet-B7 + CBAM, each with one regression output."""
import types

import timm
import torch
import torch.nn as nn

SETTINGS = {
    "convnextv2": dict(timm="convnextv2_base.fcmae_ft_in22k_in1k_384", size=512, clahe=False),
    "b7_cbam": dict(timm="tf_efficientnet_b7_ns", size=768, clahe=True),
}


class ChannelAttention(nn.Module):
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(channels // ratio, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        peak = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg + peak)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.conv1(torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], 1)))


class CBAM(nn.Module):
    """Convolutional block attention module (Woo et al., ECCV 2018)."""

    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)


class B7CBAM(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = timm.create_model(SETTINGS["b7_cbam"]["timm"], pretrained=pretrained, num_classes=0)
        self.cbam = CBAM(self.encoder.num_features)
        self.head = nn.Linear(self.encoder.num_features, 1)

    def forward(self, x):
        x = self.cbam(self.encoder.forward_features(x))
        return self.head(x.float().mean((2, 3)))


class _FP32Head(nn.Linear):
    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return nn.functional.linear(x.float(), self.weight, self.bias)


def _to_fp32(module, args):
    return tuple(a.float() if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a in args)


def _fp32_grn(self, x):
    with torch.autocast(x.device.type, enabled=False):
        x = x.float()
        norm = x.norm(p=2, dim=self.spatial_dim, keepdim=True)
        ratio = norm / (norm.mean(dim=self.channel_dim, keepdim=True) + self.eps)
        return x + torch.addcmul(self.bias.view(self.wb_shape), self.weight.view(self.wb_shape), x * ratio)


def _keep_residuals_in_fp32(net):
    """bfloat16 autocast keeps residual streams, response normalisation and the head in float32."""
    for m in net.modules():
        kind = type(m).__name__
        if kind in ("ConvNeXtBlock", "InvertedResidual", "DepthwiseSeparableConv", "EdgeResidual"):
            m.register_forward_pre_hook(_to_fp32)
        if kind == "GlobalResponseNorm":
            m.forward = types.MethodType(_fp32_grn, m)
    net.head.register_forward_pre_hook(_to_fp32)
    for m in net.head.modules():
        if type(m) is nn.Linear:
            m.__class__ = _FP32Head


def create(name, pretrained=False):
    if name == "b7_cbam":
        net = B7CBAM(pretrained)
    else:
        net = timm.create_model(SETTINGS[name]["timm"], pretrained=pretrained, num_classes=1, drop_path_rate=0.0)
    _keep_residuals_in_fp32(net)
    return net


def load_checkpoint(name, path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = create(name)
    net.load_state_dict(state.get("state", state))
    return net.to(device).eval()
