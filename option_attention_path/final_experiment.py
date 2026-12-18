"""Confirmatory runs, held-out tuning, and two targeted mechanism checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from pathlib import Path

from experiment import (Attention, BATCH, CLASSES, Recurrent, THRESHOLD, WIDTH,
                        evaluate, generator, sample)
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).parent / "results" / "final"
LENGTHS = (32, 128)
DISTANCES = (4, 24)
OPTIMIZERS = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}
RATES = {"adam": (0.003, 0.01, 0.03, 0.06), "sgd": (0.1, 0.4, 1.2, 2.4)}
REFERENCE = {"adam": 0.01, "sgd": 0.4}
TUNE = (4101, 4102, 4103)
TEST = tuple(range(4201, 4211))
EVAL = 512
EVERY = 25
RECALL_KEYS = 256
RECALL_QUERIES = 4


@dataclass(frozen=True)
class Run:
    arm: str
    opt: str
    n: int
    d: int
    seed: int
    lr: float

    @property
    def steps(self):
        return 1400 if self.arm.startswith("recall") else 1000

    @property
    def name(self):
        return f"{self.arm}_{self.opt}_n{self.n}_d{self.d}_s{self.seed}_lr{self.lr:g}"


def cells():
    for arm in ("base", "lstm", "chrono"):
        yield from ((arm, *rest) for rest in product(OPTIMIZERS, LENGTHS, DISTANCES))
    yield from (("logn", opt, 128, d) for opt, d in product(OPTIMIZERS, DISTANCES))
    for arm in ("recall", "recall_log"):
        yield from ((arm, opt, n, 0) for opt, n in product(OPTIMIZERS, LENGTHS)
                    if (arm, n) != ("recall_log", 32))


def recall_sample(rng, count, n):
    # Unique per example; suffix and query indices pair across lengths.
    keys = torch.rand((count, RECALL_KEYS), generator=rng).argsort()[:, -n:]
    values = torch.randint(CLASSES, (count, 128), generator=rng)[:, -n:]
    indices = n - 1 - torch.rand((count, 24), generator=rng).argsort()[:, :RECALL_QUERIES]
    return keys, values, keys.gather(1, indices), values.gather(1, indices)


class Recall(Attention):
    """One terminal attention row per query; fixed keys shared by both streams."""
    def __init__(self, scale):
        super().__init__("none")
        del self.embed
        self.register_buffer("codes", F.normalize(torch.randn(
            RECALL_KEYS, WIDTH, generator=generator(707)), dim=1) * math.sqrt(WIDTH))
        self.value_codes = nn.Embedding(CLASSES, WIDTH)
        self.scale = scale

    def forward(self, keys, values, queries):
        batch, n = keys.shape
        q = self.query(self.codes[queries]).reshape(batch, RECALL_QUERIES, 2, -1)
        k = self.key(self.codes[keys]).reshape(batch, n, 2, -1)
        v = self.value(self.value_codes(values)).reshape(batch, n, 2, -1)
        scores = q.transpose(1, 2) @ k.permute(0, 2, 3, 1) / math.sqrt(WIDTH // 2)
        if self.scale:
            scores = scores * (math.log(n) / math.log(32))
        h = self.out((scores.softmax(dim=-1) @ v.transpose(1, 2)).transpose(1, 2)
                     .reshape(batch, RECALL_QUERIES, WIDTH))
        return self.readout(h + self.ff(h))


def model_for(config):
    if config.arm.startswith("recall"):
        return Recall(config.arm == "recall_log")
    if config.arm in ("lstm", "chrono"):
        model = Recurrent()
        if config.arm == "chrono":
            hidden = model.lstm.hidden_size
            # Effective b_f=log(U), b_i=-b_f, U ~ Uniform(1, 24).
            # Keep the draw independent of model/data RNG and fixed across n,d.
            bias = (1 + 23 * torch.rand(hidden, generator=generator(600_000 + config.seed))).log()
            with torch.no_grad():
                model.lstm.bias_ih_l0[:hidden].copy_(-bias)
                model.lstm.bias_ih_l0[hidden:2 * hidden].copy_(bias)
                model.lstm.bias_hh_l0[:2 * hidden].zero_()
        return model
    model = Attention("logn" if config.arm in ("logn", "sharpen_only") else "none")
    if config.arm in ("sharpen_only", "score_backward"):
        beta = math.log(config.n + 1) / math.log(33)
        factor = 1 / beta if config.arm == "sharpen_only" else beta

        def change_backward(_module, _inputs, value):
            return value.detach() + factor * (value - value.detach())

        model.query.register_forward_hook(change_backward)
        model.key.register_forward_hook(change_backward)
    return model


def data_for(config, split, count, rng=None):
    if rng is None:
        rng = generator(split + config.seed)
    if config.arm.startswith("recall"):
        return recall_sample(rng, count, config.n)
    return sample(rng, count, config.n, config.d)


@torch.inference_mode()
def metrics(model, data, recall):
    if not recall:
        return evaluate(model, data)
    correct = loss = 0.0
    for keys, values, queries, labels in zip(*(x.split(128) for x in data)):
        logits = model(keys, values, queries).reshape(-1, CLASSES)
        truth = labels.flatten()
        correct += (logits.argmax(1) == truth).sum().item()
        loss += F.cross_entropy(logits, truth, reduction="sum").item()
    size = data[-1].numel()
    return correct / size, loss / size


def result_path(run, phase):
    return OUT / phase / (run.name + ".json")


def check_event(curve):
    for left, right in zip(curve, curve[1:]):
        if min(left[1], right[1]) >= THRESHOLD:
            return right[0], True
    return curve[-1][0], False


def execute(config, phase):
    path = result_path(config, phase)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["config"] != asdict(config):
            raise ValueError(f"Configuration mismatch: {path}")
        return
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.manual_seed(config.seed)
    recall = config.arm.startswith("recall")
    model = model_for(config)
    optimizer = OPTIMIZERS[config.opt](model.parameters(), lr=config.lr)
    train_rng = generator(800_000 + config.seed)
    val = data_for(config, 900_000, EVAL)
    curve = [(0, *metrics(model, val, recall))]
    for step in range(1, config.steps + 1):
        first, second, third, fourth = data_for(config, 0, BATCH, rng=train_rng)
        optimizer.zero_grad(set_to_none=True)
        if recall:
            logits = model(first, second, third).reshape(-1, CLASSES)
            target = fourth.flatten()
        else:
            logits = model(first, second)
            target = third
        F.cross_entropy(logits, target).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if config.arm in ("marker", "marker_down"):
            # Apply only after clipping, so other gradients are unchanged at a
            # fixed parameter state. From next step the trajectories may differ.
            factor = (config.n + 1) / 33 if config.arm == "marker" else 33 / 129
            model.embed.marker.grad.mul_(factor)
        optimizer.step()
        if step % EVERY == 0:
            curve.append((step, *metrics(model, val, recall)))
    observed, event = check_event(curve)
    row = dict(config=asdict(config), curve=curve, time=observed, event=event)
    if phase != "tune":
        row["test"] = metrics(model, data_for(config, 1_000_000, 1024), recall)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    pending.replace(path)


def tune_runs():
    return [Run(*cell, seed, lr) for cell in cells()
            for seed, lr in product(TUNE, RATES[cell[1]])]


def selected_rates():
    chosen = {}
    for cell in cells():
        def score(lr):
            items = [json.loads(result_path(Run(*cell, seed, lr), "tune").read_text())
                     for seed in TUNE]
            return sum(x["time"] for x in items), sum(x["curve"][-1][2] for x in items), lr
        chosen[cell] = min(RATES[cell[1]], key=score)
    return chosen


def test_runs():
    return [Run(*cell, seed, lr) for cell, lr in selected_rates().items() for seed in TEST]


def fixed_runs():
    arms = [("base", opt, n, d) for opt, n, d in product(OPTIMIZERS, LENGTHS, DISTANCES)]
    arms += [(arm, opt, 128, d) for arm, opt, d in
             product(("marker", "logn"), OPTIMIZERS, DISTANCES)]
    return [Run(*cell, seed, REFERENCE[cell[1]]) for cell, seed in product(arms, TEST)]


def reverse_runs():
    arms = [("marker_down", opt, 32, d) for opt, d in product(OPTIMIZERS, DISTANCES)]
    return [Run(*cell, seed, REFERENCE[cell[1]]) for cell, seed in product(arms, TEST)]


def mechanism_runs():
    arms = [(arm, opt, 128, d)
            for arm, opt, d in product(("sharpen_only", "score_backward"), OPTIMIZERS, DISTANCES)]
    arms += [(arm, opt, n, 24)
             for arm, opt, n in product(("lstm", "chrono"), OPTIMIZERS, LENGTHS)]
    runs = [Run(*cell, seed, REFERENCE[cell[1]]) for cell, seed in product(arms, TEST)]
    rates = selected_rates()
    for opt in OPTIMIZERS:
        base = ("recall", opt, 128, 0)
        logn = ("recall_log", opt, 128, 0)
        if rates[base] != rates[logn]:
            runs.extend(Run(*logn, seed, rates[base]) for seed in TEST)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=10, choices=range(1, 15))
    parser.add_argument("phase", choices=("all", "tune", "test", "fixed", "reverse", "mechanisms"))
    args = parser.parse_args()
    stages = {"tune": tune_runs, "test": test_runs, "fixed": fixed_runs,
              "reverse": reverse_runs, "mechanisms": mechanism_runs}
    for name in (("tune", "test", "fixed", "reverse", "mechanisms") if args.phase == "all" else (args.phase,)):
        folder = OUT / name
        folder.mkdir(exist_ok=True, parents=True)
        runs = stages[name]()
        print(f"{name}: {len(runs)}", flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(execute, run, name) for run in runs]
            for i, future in enumerate(futures, start=1):
                future.result()
                if i % 25 == 0 or i == len(futures):
                    print(f"{name}: {i}/{len(futures)}", flush=True)
        if name == "tune":
            rates = {"|".join(map(str, cell)): rate for cell, rate in selected_rates().items()}
            (OUT / "selected_rates.json").write_text(json.dumps(rates, indent=2) + "\n")


if __name__ == "__main__":
    main()
