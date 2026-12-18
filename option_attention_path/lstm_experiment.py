"""Standalone LSTM experiment: token distance, standard vs chrono gates, and gradient decay.

By default, this script prints the verified results already saved in
results/final/summary.json. Use --train to rerun a small reproducible grid.
"""

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "results" / "final" / "summary.json"
RESULTS = ROOT / "results" / "lstm_standalone"

CLASSES = 8
WIDTH = 24
BATCH = 32
MAX_LENGTH = 128
THRESHOLD = 0.90


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def sample(rng: torch.Generator, count: int, n: int, d: int):
    """Create n tokens; the unique marked token is d positions from the query."""
    values = torch.randint(CLASSES, (count, MAX_LENGTH), generator=rng)[:, -n:].contiguous()
    index = torch.full((count,), n - d, dtype=torch.long)
    target = values.gather(1, index[:, None]).squeeze(1)
    marks = torch.zeros_like(values)
    marks.scatter_(1, index[:, None], 1)
    return values, marks, target


class MarkedInput(nn.Module):
    def __init__(self):
        super().__init__()
        self.value_embedding = nn.Embedding(CLASSES + 1, WIDTH)
        self.marker = nn.Parameter(torch.randn(WIDTH) / 2)

    def forward(self, values, marks):
        query = values.new_full((len(values), 1), CLASSES)
        tokens = torch.cat((values, query), dim=1)
        marker_column = F.pad(marks, (0, 1))
        return self.value_embedding(tokens) + marker_column.unsqueeze(-1) * self.marker


class LSTMExperiment(nn.Module):
    def __init__(self, chrono: bool = False, seed: int = 0):
        super().__init__()
        self.embed = MarkedInput()
        self.lstm = nn.LSTM(WIDTH, 22, batch_first=True)
        self.readout = nn.Linear(22, CLASSES)

        if chrono:
            torch.manual_seed(seed)
            hidden = self.lstm.hidden_size
            bias = (1 + 23 * torch.rand(hidden, generator=generator(600_000 + seed))).log()
            with torch.no_grad():
                # PyTorch stores input, forget, cell, and output gates in order.
                self.lstm.bias_ih_l0[:hidden].copy_(-bias)
                self.lstm.bias_hh_l0[:hidden].zero_()
                self.lstm.bias_ih_l0[hidden:2 * hidden].copy_(bias)
                self.lstm.bias_hh_l0[hidden:2 * hidden].zero_()

    def forward(self, values, marks):
        _, (hidden, _) = self.lstm(self.embed(values, marks))
        return self.readout(hidden[0])


@dataclass(frozen=True)
class Run:
    arm: str
    optimizer: str
    n: int
    d: int
    seed: int
    lr: float
    max_steps: int = 1000


@torch.inference_mode()
def accuracy(model, data):
    values, marks, target = data
    correct = 0
    for start in range(0, len(target), 128):
        stop = start + 128
        logits = model(values[start:stop], marks[start:stop])
        correct += (logits.argmax(1) == target[start:stop]).sum().item()
    return correct / len(target)


def check_event(curve):
    """The event is the second consecutive validation result at 90%+ accuracy."""
    previous = False
    for step, acc in curve:
        if previous and acc >= THRESHOLD:
            return step
        previous = acc >= THRESHOLD
    return curve[-1][0]


def run_once(config: Run):
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    model = LSTMExperiment(config.arm == "chrono", config.seed)
    optimizer = (torch.optim.Adam if config.optimizer == "adam" else torch.optim.SGD)(
        model.parameters(), lr=config.lr
    )

    train_rng = generator(800_000 + config.seed)
    validation = sample(generator(900_000 + config.seed), 512, config.n, config.d)
    curve = [(0, accuracy(model, validation))]

    for step in range(1, config.max_steps + 1):
        values, marks, target = sample(train_rng, BATCH, config.n, config.d)
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(values, marks), target).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0:
            curve.append((step, accuracy(model, validation)))

    event = check_event(curve)
    return {
        "arm": config.arm,
        "optimizer": config.optimizer,
        "n": config.n,
        "d": config.d,
        "seed": config.seed,
        "lr": config.lr,
        "event_steps": event,
        "event_reached": curve[-1][1] >= THRESHOLD and event < config.max_steps,
        "final_accuracy": curve[-1][1],
    }


def run_grid(seeds, max_steps):
    rates = {
        ("standard", "adam"): 0.01,
        ("standard", "sgd"): 0.4 ,
        ("chrono", "adam"): 0.01,
        ("chrono", "sgd"): 0.4,
    }
    runs = []
    for arm in ("standard", "chrono"):
        for optimizer in ("adam", "sgd"):
            for n in (32, 128):
                for d in (4, 24):
                    for seed in seeds:
                        lr = rates[(arm, optimizer)]
                        runs.append(run_once(Run(
                            arm=arm,
                            optimizer=optimizer,
                            n=n,
                            d=d,
                            seed=seed,
                            lr=lr,
                            max_steps=max_steps,
                        )))

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=runs[0].keys())
        writer.writeheader()
        writer.writerows(runs)

    print("| Arm | Optimizer | n | d | 90% event runs | Mean steps | Final accuracy |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for arm in ("standard", "chrono"):
        for optimizer in ("adam", "sgd"):
            for n in (32, 128):
                for d in (4, 24):
                    rows = [r for r in runs if r["arm"] == arm and r["optimizer"] == optimizer
                            and r["n"] == n and r["d"] == d]
                    reached = sum(r["event_reached"] for r in rows)
                    mean_steps = sum(r["event_steps"] for r in rows) / len(rows)
                    mean_accuracy = sum(r["final_accuracy"] for r in rows) / len(rows)
                    print(f"| {arm} | {optimizer} | {n} | {d} | {reached}/{len(rows)} | "
                          f"{mean_steps:.1f} | {100 * mean_accuracy:.1f}% |")


def direct_jacobian_table():
    print("\nDirect cell-state gradient: f^d")
    print("| Forget gate f | d=4 | d=12 | d=24 | d=48 |")
    print("|---:|---:|---:|---:|---:|")
    for f in (0.5, 0.9, 0.99):
        values = " | ".join(f"{f**d:.6g}" for d in (4, 12, 24, 48))
        print(f"| {f:.2f} | {values} |")


def print_verified_table():
    data = json.loads(SUMMARY.read_text())
    cells = data["cells"]["test"]
    print("| Arm | Optimizer | n | d | LR | Runs reaching 90% | Mean steps | Final accuracy |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for arm in ("lstm", "chrono"):
        for optimizer in ("adam", "sgd"):
            for n in (32, 128):
                for d in (4, 24):
                    key = f"{arm}|{optimizer}|{n}|{d}"
                    cell = cells.get(key)
                    if not cell:
                        continue
                    lr = data["rates"][key]
                    label = "Standard LSTM" if arm == "lstm" else "Chrono-LSTM"
                    accuracy = cell["accuracy"][-1] if cell["accuracy"] else 0.0
                    print(f"| {label} | {optimizer.upper()} | {n} | {d} | {lr:g} | "
                          f"{cell['events']}/10 | {cell['time']:.1f} | {100 * accuracy:.2f}% |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="rerun the small standalone grid")
    parser.add_argument("--seeds", type=int, nargs="+", default=[4201, 4202, 4203])
    parser.add_argument("--max-steps", type=int, default=1000)
    args = parser.parse_args()

    torch.set_num_threads(1)
    print_verified_table()
    direct_jacobian_table()
    if args.train:
        print("\n## Standalone rerun")
        run_grid(args.seeds, args.max_steps)


if __name__ == "__main__":
    main()
