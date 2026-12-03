"""Shared code: data on device, VGG13-bn with anti-aliased / APS downsampling, shifts.

Testbed follows Zhang (ICML 2019, Sec. 3.1 and Supp. A): CIFAR-10, VGG13-bn,
circular padding in every conv/pool and circular shifts, so that any loss of
shift invariance comes from the downsampling layers only.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "cifar10")
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

# Zhang (2019) filters: outer product of these 1-D taps with themselves.
FILTERS = {
    "delta1": [1.0],
    "rect2": [1.0, 1.0],
    "tri3": [1.0, 2.0, 1.0],
    "bin5": [1.0, 4.0, 6.0, 4.0, 1.0],
    "bin7": [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0],
}


def cpad(x, lo, hi):
    """Circular pad of the last two dims that may wrap more than once (small maps)."""
    H, W = x.shape[-2:]
    ih = torch.arange(-lo, H + hi, device=x.device) % H
    iw = torch.arange(-lo, W + hi, device=x.device) % W
    return x[:, :, ih][:, :, :, iw]


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else
                        "cuda" if torch.cuda.is_available() else "cpu")


def load_cifar(dev):
    """Returns normalised float tensors already on `dev`.
    Source: uoft-cs/cifar10 parquet on Hugging Face (sha256 train 8428b53a..., test 841389e6...),
    converted to data/cifar10/{train,test}.npz (uint8 NHWC). Train channel means match the
    canonical CIFAR-10 values (0.4914, 0.4822, 0.4465)."""
    def read(split):
        d = np.load(os.path.join(DATA, f"{split}.npz"))
        x = torch.tensor(d["x"]).permute(0, 3, 1, 2).float() / 255.0
        return ((x - MEAN) / STD).to(dev), torch.tensor(d["y"]).to(dev)

    xtr, ytr = read("train")
    xte, yte = read("test")
    return xtr, ytr, xte, yte


# ---------------------------------------------------------------- shifts
def shift(x, dy, dx, mode="circular"):
    """Shift a batch by per-sample integer offsets (dy, dx: LongTensor [B]).
    circular: torch.roll semantics, out[h, w] = x[(h - dy) % H, (w - dx) % W].
    zeros: same but pixels shifted in from outside are 0 (in normalised space,
    i.e. dataset mean), pixels shifted out are lost."""
    B, C, H, W = x.shape
    hh = torch.arange(H, device=x.device)
    ww = torch.arange(W, device=x.device)
    src_h = hh[None, :] - dy[:, None]          # [B, H]
    src_w = ww[None, :] - dx[:, None]          # [B, W]
    ih = (src_h % H)[:, None, :, None].expand(B, C, H, W)
    out = torch.gather(x, 2, ih)
    iw = (src_w % W)[:, None, None, :].expand(B, C, H, W)
    out = torch.gather(out, 3, iw)
    if mode == "zeros":
        valid = ((src_h >= 0) & (src_h < H))[:, :, None] & ((src_w >= 0) & (src_w < W))[:, None, :]
        out = out * valid[:, None].to(out.dtype)
    return out


# ---------------------------------------------------------------- downsampling
class Down(nn.Module):
    """Replaces MaxPool2d(2, 2).

    kind = 'blur': Subsample_2 o Blur_m o Max_2(stride 1)   (Zhang's MaxBlurPool;
                   m = 1 'delta1' is exactly MaxPool2d(2, 2)).
    kind = 'aps':  APS_2 o Blur_m o Max_2(stride 1)          (Chaman & Dokmanic 2021:
                   keep the polyphase component with the largest l2 norm).
    pad = 'circular' or 'zeros' (zeros mode: max pads with -inf, blur with reflect,
    as in the antialiased-cnns release).
    """

    def __init__(self, channels, filt="delta1", kind="blur", pad="circular"):
        super().__init__()
        taps = torch.tensor(FILTERS[filt])
        k = taps[:, None] * taps[None, :]
        k = k / k.sum()
        self.m = len(taps)
        self.register_buffer("k", k[None, None].repeat(channels, 1, 1, 1))
        self.channels, self.kind, self.pad = channels, kind, pad

    def forward(self, x):
        # dense 2x2 max, stride 1: window [j, j+1] -> pad one on right/bottom
        if self.pad == "circular":
            x = cpad(x, 0, 1)
        else:
            x = F.pad(x, (0, 1, 0, 1), value=float("-inf"))
        x = F.max_pool2d(x, 2, stride=1)
        if self.m > 1:
            lo, hi = (self.m - 1) // 2, self.m // 2
            if self.pad == "circular":
                x = cpad(x, lo, hi)
            else:   # reflect needs pad < size; on tiny maps fall back to replicate
                x = F.pad(x, (lo, hi, lo, hi), mode="reflect" if max(lo, hi) < min(x.shape[-2:]) else "replicate")
            x = F.conv2d(x, self.k, groups=self.channels)
        if self.kind == "blur":
            return x[:, :, ::2, ::2]
        # APS: four polyphase components, pick argmax l2 norm per sample
        comps = torch.stack([x[:, :, i::2, j::2] for i in (0, 1) for j in (0, 1)], 1)  # B,4,C,h,w
        norms = comps.flatten(2).norm(dim=2)                                           # B,4
        idx = norms.argmax(1)
        return comps[torch.arange(x.shape[0], device=x.device), idx]


CFG = [64, 64, "D", 128, 128, "D", 256, 256, "D", 512, 512, "D", 512, 512, "D"]


class VGG13(nn.Module):
    def __init__(self, filt="delta1", kind="blur", pad="circular", num_classes=10):
        super().__init__()
        layers, c = [], 3
        for v in CFG:
            if v == "D":
                layers.append(Down(c, filt, kind, pad))
            else:
                layers += [nn.Conv2d(c, v, 3, padding=1, padding_mode=pad, bias=False),
                           nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                c = v
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def tag(filt, kind, pad, aug, seed):
    return f"{kind}-{filt}_{pad}_aug{aug}_s{seed}"
