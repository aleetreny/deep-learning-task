"""Exploratory depth and forget-bias checks at the four corner cells."""
import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiment import WIDTH, Attention, Recurrent, Run, train


class CausalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 32),
                                nn.GELU(), nn.Linear(32, WIDTH))

    def forward(self, x):
        batch, count, _ = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch, count, 3, 2, WIDTH // 2)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        hidden = x + self.out(attended.transpose(1, 2).reshape_as(x))
        return hidden + self.ff(hidden)


class CausalAttention(Attention):
    def __init__(self):
        super().__init__("none")
        self.first = CausalBlock()

    def from_embeddings(self, x):
        return super().from_embeddings(self.first(x))


def build(name):
    if name == "causal2":
        return CausalAttention()
    model = Recurrent()
    size = model.lstm.hidden_size
    # PyTorch adds bias_ih and bias_hh. Only shift one of them.
    with torch.no_grad():
        model.lstm.bias_ih_l0[size:2 * size].add_(2.0)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--study", choices=("architecture", "rate"), default="architecture")
    args = parser.parse_args()
    root = Path(__file__).parent / "results"
    study = "sensitivity" if args.study == "architecture" else "rate_sensitivity"
    directory = root / study
    directory.mkdir(parents=True, exist_ok=True)
    if args.study == "architecture":
        rates = {"adam": 0.01, "sgd": 0.4}
        models, distances, builder = ("forget2", "causal2"), (4, 24), build
    else:
        rates = {"adam": 0.005, "sgd": 0.2}
        models, distances, builder = ("none",), (12,), Attention
    runs = [Run(model, opt, n, d, seed, rates[opt], 1600)
            for model, opt, n, d, seed in itertools.product(
                models, rates, (32, 128), distances, range(201, 206))]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(train, run, directory, True, builder) for run in runs]
        rows = [future.result() for future in futures]
    with (root / f"{study}_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
