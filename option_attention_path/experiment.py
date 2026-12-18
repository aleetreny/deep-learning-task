"""CPU marked-value retrieval, with paired seeds across the factorial cells."""
import argparse
import csv
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import torch
from torch import nn
from torch.nn import functional as F

CLASSES = 8
MAX_LENGTH = 128
WIDTH = 24
BATCH = 32
EVAL_SIZE = 768
THRESHOLD = 0.90


@dataclass(frozen=True)
class Run:
    model: str
    optimizer: str
    n: int
    d: int
    seed: int
    lr: float
    steps: int
    every: int = 50

    @property
    def name(self):
        return f"{self.model}_{self.optimizer}_n{self.n}_d{self.d}_s{self.seed}_lr{self.lr:g}"


def generator(seed):
    return torch.Generator().manual_seed(seed)


def sample(rng, count, n, d, mode="matched"):
    # Suffix coupling across n. Prefix tokens are independent distractors.
    values = torch.randint(CLASSES, (count, MAX_LENGTH), generator=rng)[:, -n:].contiguous()
    index = torch.full((count, 1), n - d, dtype=torch.long)
    if mode == "new_distance":
        possible = torch.arange(1, n)
        possible = possible[possible != d]
        index = (n - possible[torch.randint(len(possible), (count, 1), generator=rng)])
    target = values.gather(1, index).squeeze(1)
    marks = torch.zeros_like(values)
    if mode != "no_marker":
        marks.scatter_(1, index, 1)
    return values, marks, target, index


class TokenInput(nn.Module):
    def __init__(self):
        super().__init__()
        self.values = nn.Embedding(CLASSES + 1, WIDTH)
        self.marker = nn.Parameter(torch.randn(WIDTH) / 2)

    def forward(self, values, marks):
        query = values.new_full((len(values), 1), CLASSES)
        tokens = torch.cat((values, query), dim=1)
        markers = F.pad(marks, (0, 1))
        return self.values(tokens) + markers.unsqueeze(-1) * self.marker


class Attention(nn.Module):
    """Terminal row of a single pre-norm Transformer block, with two heads."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.embed = TokenInput()
        self.norm = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 32), nn.GELU(),
                                nn.Linear(32, WIDTH))
        self.readout = nn.Linear(WIDTH, CLASSES)
        if variant == "absolute":
            self.position = nn.Parameter(torch.randn(MAX_LENGTH + 1, WIDTH) / 4)

    @staticmethod
    def rotate(x, pos):
        size = x.shape[-1]
        omega = 10000.0 ** (-torch.arange(0, size, 2, dtype=x.dtype) / size)
        phase = pos[:, None] * omega
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * phase.cos() - odd * phase.sin(),
                            even * phase.sin() + odd * phase.cos()), dim=-1).flatten(-2)

    def encode(self, values, marks):
        x = self.embed(values, marks)
        if self.variant == "absolute":
            x = x + self.position[:x.shape[1]]
        return x

    def from_embeddings(self, x):
        batch, count, _ = x.shape
        head_width = WIDTH // 2
        normalized = self.norm(x)
        q = self.query(normalized[:, -1:]).view(batch, 1, 2, head_width).transpose(1, 2)
        k = self.key(normalized).view(batch, count, 2, head_width).transpose(1, 2)
        v = self.value(normalized).view(batch, count, 2, head_width).transpose(1, 2)
        if self.variant == "rope":
            pos = torch.arange(count)
            q = self.rotate(q, pos[-1:])
            k = self.rotate(k, pos)
        scores = (q @ k.transpose(-1, -2)).squeeze(2) / math.sqrt(head_width)
        if self.variant == "alibi":
            slopes = x.new_tensor([1 / 16, 1 / 256])
            scores = scores - slopes[:, None] * torch.arange(count - 1, -1, -1)
        if self.variant == "logn":
            scores = scores * (math.log(count) / math.log(33))
        weights = scores.softmax(-1)
        context = (weights.unsqueeze(2) @ v).reshape(batch, WIDTH)
        h = x[:, -1] + self.out(context)
        return self.readout(h + self.ff(h)), weights

    def forward(self, values, marks):
        return self.from_embeddings(self.encode(values, marks))[0]


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = TokenInput()
        self.lstm = nn.LSTM(WIDTH, 22, batch_first=True)
        self.readout = nn.Linear(22, CLASSES)

    def encode(self, values, marks):
        return self.embed(values, marks)

    def from_embeddings(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.readout(hidden[0]), None

    def forward(self, values, marks):
        return self.from_embeddings(self.encode(values, marks))[0]


def build_model(name):
    return Recurrent() if name == "lstm" else Attention(name)


@torch.inference_mode()
def evaluate(model, data):
    values, marks, target, _ = data
    correct = 0
    loss = 0.0
    for xs, ms, ys in zip(values.split(128), marks.split(128), target.split(128)):
        logits = model(xs, ms)
        correct += (logits.argmax(1) == ys).sum().item()
        loss += F.cross_entropy(logits, ys, reduction="sum").item()
    return correct / len(target), loss / len(target)


def diagnostic(model, config):
    values, marks, targets, indices = sample(generator(500_000 + config.seed), 64, config.n, config.d)
    x = model.encode(values, marks).detach().requires_grad_()
    logits, attention = model.from_embeddings(x)
    loss = F.cross_entropy(logits, targets, reduction="sum")
    gradients, = torch.autograd.grad(loss, x)
    indices = indices.squeeze(1)
    rows = torch.arange(len(indices))
    relevant_grad = gradients[rows, indices].norm(dim=-1).mean().item()
    result = {"gradient_target": relevant_grad}
    if attention is not None:
        result["attention_target"] = attention[rows, :, indices].mean().item()
        result["attention_entropy"] = -(attention * attention.clamp_min(1e-30).log()).sum(-1).mean().item()
    return result


def train(config, directory, holdout, model_builder=build_model):
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.manual_seed(config.seed)
    model = model_builder(config.model)
    optimizer_type = torch.optim.Adam if config.optimizer == "adam" else torch.optim.SGD
    optimizer = optimizer_type(model.parameters(), lr=config.lr)
    train_rng = generator(100_000 + config.seed)
    validation_rng = generator(200_000 + config.seed)
    val = sample(validation_rng, EVAL_SIZE, config.n, config.d)
    path = directory / f"{config.name}.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["config"] != asdict(config):
            raise ValueError(f"Config mismatch for {path}")
        return previous["summary"]
    start = time.monotonic()
    event = None
    previous_above = False
    metrics = []
    snapshots = [dict(step=0, **diagnostic(model, config))]
    for step in range(config.steps + 1):
        if step:
            values, marks, targets, _ = sample(train_rng, BATCH, config.n, config.d)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(values, marks), targets).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        if step % config.every == 0 or step == config.steps:
            accuracy, loss = evaluate(model, val)
            if not math.isfinite(loss):
                raise FloatingPointError(config)
            metrics.append({"step": step, "val_accuracy": accuracy, "val_loss": loss})
            above = accuracy >= THRESHOLD
            if previous_above and above and event is None:
                event = step
            previous_above = above
        if step in (config.steps // 2, config.steps):
            snapshots.append(dict(step=step, **diagnostic(model, config)))
    summary = dict(asdict(config), event=event is not None,
                   observed_step=event if event is not None else config.steps,
                   val_accuracy=accuracy,
                   seconds=time.monotonic() - start,
                   parameters=sum(p.numel() for p in model.parameters()))
    if holdout:
        for mode in ("matched", "new_distance", "no_marker"):
            rng = generator(300_000 + config.seed)
            batch = sample(rng, EVAL_SIZE, config.n, config.d, mode)
            summary[f"test_{mode}"], _ = evaluate(model, batch)
    payload = dict(config=asdict(config), summary=summary, curve=metrics, diagnostics=snapshots)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
    print(f"{config.name} {summary['observed_step']:4} {summary['event']} "
          f"{summary['val_accuracy']:.3f} {summary['seconds']:.1f}s", flush=True)
    return summary


def make_runs(phase, config_path):
    if phase == "pilot":
        settings = {"adam": (0.003, 0.01), "sgd": (0.10, 0.40)}
        return [Run(model, optimizer, n, d, 101, lr, 400)
                for model, (n, d), optimizer in itertools.product(("none", "lstm"),
                                                                 ((32, 4), (128, 24)),
                                                                 settings)
                for lr in settings[optimizer]]
    design = json.loads(config_path.read_text())
    rates = design["rates"]
    return [Run(model, optimizer, n, d, seed, rates["lstm" if model == "lstm" else "attention"][optimizer],
                design["max_steps"], design["eval_every"])
            for model, optimizer, n, d, seed in itertools.product(
                design["model"], design["optimizer"], design["n"], design["d"], design["seeds"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "main"))
    parser.add_argument("--jobs", type=int, default=6, choices=range(1, 9))
    parser.add_argument("--design", type=Path, default=Path(__file__).with_name("design.json"))
    args = parser.parse_args()
    root = Path(__file__).parent / "results"
    run_dir = root / args.phase
    run_dir.mkdir(parents=True, exist_ok=True)
    runs = make_runs(args.phase, args.design)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(train, run, run_dir, args.phase == "main") for run in runs]
        summaries = [future.result() for future in futures]
    with (root / f"{args.phase}_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
