"""Fresh fixed-rate checks for position, depth and width of context."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from experiment import Attention, WIDTH, Run, train
from final_experiment import REFERENCE, TEST
from sensitivity import CausalBlock

OUT = Path(__file__).parent / "results" / "final" / "extensions"


class Sinusoidal(Attention):
    def encode(self, values, marks):
        x = super().encode(values, marks)
        phase = torch.arange(x.shape[1], dtype=x.dtype)[:, None] * (
            10000.0 ** (-torch.arange(0, WIDTH, 2, dtype=x.dtype) / WIDTH))
        return x + torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class DepthBlock(CausalBlock):
    def __init__(self, causal):
        super().__init__()
        self.causal = causal

    def forward(self, x):
        batch, count, _ = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch, count, 3, 2, WIDTH // 2)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        context = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        hidden = x + self.out(context.transpose(1, 2).reshape_as(x))
        return hidden + self.ff(hidden)


class DeepAttention(Attention):
    def __init__(self, causal):
        super().__init__("none")
        self.first = DepthBlock(causal)

    def from_embeddings(self, x):
        return super().from_embeddings(self.first(x))


def build(name):
    if name == "sinusoidal":
        return Sinusoidal("none")
    if name in ("causal2", "global2"):
        return DeepAttention(causal=name == "causal2")
    return Attention(name)


def configs(study):
    corners = tuple(product((32, 128), (4, 24)))
    if study == "position":
        designs = [(m, n, d) for m in ("absolute", "sinusoidal", "rope", "alibi", "causal2", "global2")
                   for n, d in corners]
    elif study == "grid":
        designs = [("none", n, d) for n, d in product((32, 64, 128), (4, 12, 24))]
    else:
        raise ValueError(study)
    return [Run(model, opt, n, d, seed, lr, 1000, 25)
            for (model, n, d), (opt, lr), seed in product(designs, REFERENCE.items(), TEST)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("position", "grid"))
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 15))
    args = parser.parse_args()
    out = OUT / args.study
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(train, cfg, out, True, build) for cfg in configs(args.study)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
