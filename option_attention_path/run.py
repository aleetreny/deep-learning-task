"""Train the marked-token and associative recall models."""
import argparse
import json
import math
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import torch
from torch import nn
from torch.nn import functional as F

RESULTS = Path(__file__).resolve().parent / "results"
CORE = ("fixed", "reverse", "theory", "tune", "test", "mechanisms")
EXTRA = ("grid", "position")
CLASSES = 8
MAX_LENGTH = 128
WIDTH = 24
BATCH = 32
EVAL_SIZE = 768
THRESHOLD = 0.90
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


@dataclass(frozen=True)
class GridRun:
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
    """Keep the last n values of the same 128-token draw."""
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


class Sinusoidal(Attention):
    def encode(self, values, marks):
        x = super().encode(values, marks)
        phase = torch.arange(x.shape[1], dtype=x.dtype)[:, None] * (
            10000.0 ** (-torch.arange(0, WIDTH, 2, dtype=x.dtype) / WIDTH))
        return x + torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class DepthBlock(nn.Module):
    def __init__(self, causal):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 32),
                                nn.GELU(), nn.Linear(32, WIDTH))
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


def recall_sample(rng, count, n):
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


def check_event(curve):
    for left, right in zip(curve, curve[1:]):
        if min(left[1], right[1]) >= THRESHOLD:
            return right[0], True
    return curve[-1][0], False


def execute(config, phase):
    """Train one seed and record the validation curve."""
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
            # Scale the marker after global clipping.
            factor = (config.n + 1) / 33 if config.arm == "marker" else 33 / 129
            model.embed.marker.grad.mul_(factor)
        optimizer.step()
        if step % EVERY == 0:
            curve.append((step, *metrics(model, val, recall)))
    observed, event = check_event(curve)
    row = dict(config=asdict(config), curve=curve, time=observed, event=event)
    if phase != "tune":
        row["test"] = metrics(model, data_for(config, 1_000_000, 1024), recall)
    return row


def train_grid(config):
    """Run a position or depth control with the original grid seeds."""
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.manual_seed(config.seed)
    model = build(config.model)
    optimizer_type = torch.optim.Adam if config.optimizer == "adam" else torch.optim.SGD
    optimizer = optimizer_type(model.parameters(), lr=config.lr)
    train_rng = generator(100_000 + config.seed)
    validation_rng = generator(200_000 + config.seed)
    val = sample(validation_rng, EVAL_SIZE, config.n, config.d)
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
    for mode in ("matched", "new_distance", "no_marker"):
        rng = generator(300_000 + config.seed)
        batch = sample(rng, EVAL_SIZE, config.n, config.d, mode)
        summary[f"test_{mode}"], _ = evaluate(model, batch)
    return dict(config=asdict(config), summary=summary, curve=metrics, diagnostics=snapshots)


def configs(study):
    corners = tuple(product((32, 128), (4, 24)))
    if study == "position":
        designs = [(m, n, d) for m in ("absolute", "sinusoidal", "rope", "alibi", "causal2", "global2")
                   for n, d in corners]
    elif study == "grid":
        designs = [("none", n, d) for n, d in product((32, 64, 128), (4, 12, 24))]
    else:
        raise ValueError(study)
    return [GridRun(model, opt, n, d, seed, lr, 1000, 25)
            for (model, n, d), (opt, lr), seed in product(designs, REFERENCE.items(), TEST)]


def cells():
    yield from (("base", *rest) for rest in product(OPTIMIZERS, LENGTHS, DISTANCES))
    yield from (("logn", opt, 128, d) for opt, d in product(OPTIMIZERS, DISTANCES))
    for arm in ("recall", "recall_log"):
        yield from ((arm, opt, n, 0) for opt, n in product(OPTIMIZERS, LENGTHS)
                    if (arm, n) != ("recall_log", 32))


def tune_runs():
    return [Run(*cell, seed, lr) for cell in cells()
            for seed, lr in product(TUNE, RATES[cell[1]])]


def selected_rates(tuning):
    chosen = {}
    for cell in cells():
        def score(lr):
            items = [tuning[Run(*cell, seed, lr).name]
                     for seed in TUNE]
            return sum(x["time"] for x in items), sum(x["curve"][-1][2] for x in items), lr
        chosen[cell] = min(RATES[cell[1]], key=score)
    return chosen


def test_runs(rates):
    return [Run(*cell, seed, lr) for cell, lr in rates.items() for seed in TEST]


def fixed_runs():
    arms = [("base", opt, n, d) for opt, n, d in product(OPTIMIZERS, LENGTHS, DISTANCES)]
    arms += [(arm, opt, 128, d) for arm, opt, d in
             product(("marker", "logn"), OPTIMIZERS, DISTANCES)]
    return [Run(*cell, seed, REFERENCE[cell[1]]) for cell, seed in product(arms, TEST)]


def reverse_runs():
    arms = [("marker_down", opt, 32, d) for opt, d in product(OPTIMIZERS, DISTANCES)]
    return [Run(*cell, seed, REFERENCE[cell[1]]) for cell, seed in product(arms, TEST)]


def mechanism_runs(rates):
    arms = [(arm, opt, 128, d)
            for arm, opt, d in product(("sharpen_only", "score_backward"), OPTIMIZERS, DISTANCES)]
    runs = [Run(*cell, seed, REFERENCE[cell[1]]) for cell, seed in product(arms, TEST)]
    for opt in OPTIMIZERS:
        base = ("recall", opt, 128, 0)
        logn = ("recall_log", opt, 128, 0)
        if rates[base] != rates[logn]:
            runs.extend(Run(*logn, seed, rates[base]) for seed in TEST)
    return runs


def runs_for(stage, tuning):
    if stage in EXTRA:
        return configs(stage)
    if stage in ("smoke", "baseline"):
        return [r for r in fixed_runs() if r.arm == "base" and
                (stage == "baseline" or (r.seed == TEST[0] and r.d == 4))]
    if stage in ("test", "mechanisms"):
        if not tuning:
            raise ValueError("Run tune first")
        rates = selected_rates(tuning)
        return test_runs(rates) if stage == "test" else mechanism_runs(rates)
    return {"fixed": fixed_runs, "reverse": reverse_runs, "tune": tune_runs}[stage]()


def read_runs(db, phase):
    rows = db.execute("SELECT name, data FROM runs WHERE phase = ?", (phase,))
    return {name: json.loads(data) for name, data in rows}


def save(db, phase, name, row):
    with db:
        db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?)",
                   (phase, name, json.dumps(row, allow_nan=False)))


def run_stage(db, pool, stage):
    if stage == "theory":
        save(db, stage, "checks", calculate())
        return
    phase = "fixed" if stage in ("smoke", "baseline") else stage
    runs = runs_for(stage, read_runs(db, "tune"))
    cached = read_runs(db, phase)
    tasks = {}
    for r in runs:
        if r.name in cached:
            if cached[r.name]["config"] != asdict(r):
                raise ValueError(f"Wrong configuration for {r.name}")
            continue
        job = pool.submit(train_grid, r) if phase in EXTRA else pool.submit(execute, r, phase)
        tasks[job] = r.name
    print(f"{stage}: {len(tasks)} to train, {len(runs) - len(tasks)} cached", flush=True)
    for i, job in enumerate(as_completed(tasks), 1):
        save(db, phase, tasks[job], job.result())
        if i % 20 == 0 or i == len(tasks):
            print(f"{stage}: {i}/{len(tasks)}", flush=True)


def attention_check():
    rng = generator(706)
    width = 6
    keys = torch.randn(width, width, generator=rng, dtype=DTYPE) / math.sqrt(width)
    values = torch.randn(width, width, generator=rng, dtype=DTYPE) / math.sqrt(width)
    query = torch.randn(width, generator=rng, dtype=DTYPE)
    upstream = torch.randn(width, generator=rng, dtype=DTYPE)
    prefix = torch.randn(512, width, generator=rng, dtype=DTYPE) / 3
    target = torch.randn(width, generator=rng, dtype=DTYPE) / 3
    rows = []
    for n in (32, 64, 128, 256, 512):
        for d in (4, 12, 24):
            i = n - d
            x = torch.cat((prefix[:i], target[None], prefix[i:n - 1])).requires_grad_()
            for mode, k, beta in (("uniform", torch.zeros_like(keys), 1.0),
                                  ("bounded", keys, 1.0),
                                  ("logn", keys, math.log(n) / math.log(32))):
                logits = (x @ k @ query) / math.sqrt(width)
                v = x @ values
                a = (beta * logits).softmax(0)
                z = a @ v
                actual, = torch.autograd.grad(z @ upstream, x)
                predicted = a[i] * (values @ upstream
                            + beta * ((v[i] - z) @ upstream) * (k @ query) / math.sqrt(width))
                torch.testing.assert_close(actual[i], predicted, rtol=1e-12, atol=1e-13)
                rows.append({"model": mode, "n": n, "d": d,
                             "attention_target": a[i].item(),
                             "actual": actual[i].norm().item(), "predicted": predicted.norm().item(),
                             "absolute_error": (actual[i] - predicted).abs().max().item()})
    return rows


def lstm_check():
    rows = []
    for forget in (0.5, 0.9, 0.99):
        for d in (4, 12, 24, 48):
            c_star = torch.tensor(0.3, dtype=DTYPE, requires_grad=True)
            c = c_star
            for t in range(d):
                c = forget * c + 0.05 * math.sin(t)
            h = 0.7 * c.tanh()
            actual, = torch.autograd.grad(h, c_star)
            predicted = (0.7 * (1 - c.detach().tanh().square()) * forget ** d).item()
            assert math.isclose(actual.item(), predicted, rel_tol=1e-12, abs_tol=0)
            rows.append({"forget": forget, "d": d, "direct_cell_product": forget ** d,
                         "actual": actual.item(), "predicted": predicted,
                         "absolute_error": abs(actual.item() - predicted)})
    return rows


DTYPE = torch.float64


def first_steps():
    rows = []
    for seed in TEST:
        for n in (32, 128):
            torch.manual_seed(seed)
            base = Attention("none").double()
            values, marks, targets, indices = sample(generator(800_000 + seed), BATCH, n, 4)
            x = base.encode(values, marks).detach().requires_grad_()
            logits, weights = base.from_embeddings(x)
            losses = F.cross_entropy(logits, targets, reduction="none")
            g, = torch.autograd.grad(losses.sum(), x)
            picked = g[torch.arange(BATCH), indices.flatten()]
            signal = picked.mean(0).norm().item()
            variability = (picked - picked.mean(0)).square().sum(dim=1).mean().sqrt().item()
            for arm, factor in (("base", 1.0), ("modified", (n + 1) / 33 if n == 128 else 33 / 129)):
                variant = {"base": "base", "modified": "marker" if n == 128 else "marker_down"}[arm]
                for opt, opt_type in (("adam", torch.optim.Adam), ("sgd", torch.optim.SGD)):
                    cfg = Run(variant, opt, n, 4, seed, REFERENCE[opt])
                    torch.manual_seed(seed)
                    model = model_for(cfg).double()
                    optimizer = opt_type(model.parameters(), lr=cfg.lr)
                    torch.testing.assert_close(model(values, marks), logits)
                    F.cross_entropy(model(values, marks), targets).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    m = model.embed.marker
                    loss_grad = m.grad.detach().clone()
                    others = [p.grad.clone() for p in model.parameters() if p is not m]
                    old = m.detach().clone()
                    m.grad.mul_(factor)
                    assert all(torch.equal(p.grad, prev) for p, prev in
                               zip((p for p in model.parameters() if p is not m), others))
                    optimizer.step()
                    expected = -cfg.lr * loss_grad * factor
                    if opt == "adam":
                        expected = expected / ((loss_grad * factor).abs() + optimizer.defaults["eps"])
                    torch.testing.assert_close(m.detach() - old, expected, atol=1e-14, rtol=1e-11)
                    rows.append(dict(seed=seed, n=n, opt=opt, arm=arm, factor=factor,
                                     grad=loss_grad.norm().item(), key_grad=model.key.weight.grad.norm().item(),
                                     update=(m.detach()-old).norm().item(), signal_noise=signal / variability,
                                     weight=weights[torch.arange(BATCH), :, indices.flatten()].mean().item()))
    return rows


def scalar_control():
    rows = []
    for n in (16, 32, 64, 128, 256, 512):
        m = n - 1
        for name, optimizer in (("sgd", torch.optim.SGD), ("adam", torch.optim.Adam)):
            s = torch.zeros((), dtype=DTYPE, requires_grad=True)
            opt = optimizer([s], lr=0.25)
            for t in range(10_000):
                p = (s - math.log(m)).sigmoid()
                if p.item() >= 0.5:
                    break
                opt.zero_grad(set_to_none=True)
                ((1 - p).square() / 2).backward()
                torch.testing.assert_close(s.grad, -p.detach() * (1 - p.detach()).square(),
                                           atol=1e-15, rtol=1e-13)
                opt.step()
            else:
                raise RuntimeError("Scalar margin did not cross threshold")
            if name == "sgd":
                assert (m - 1) / 0.25 <= t <= (m - 1) * 8 * math.exp(0.25) / 0.25 + 1
            rows.append(dict(n=n, optimizer=name, steps=t))
    return rows


def critical_check():
    rows = []
    for n in (32, 128, 512, 2048, 8192):
        for gamma in (0.5, 1.0, 1.5):
            m = n - 1
            beta = gamma * math.log(m)
            delta = torch.tensor(1.0, dtype=DTYPE, requires_grad=True)
            logits = torch.cat((delta[None], torch.zeros(m, dtype=DTYPE)))
            mass = (beta * logits).softmax(0)[0]
            grad, = torch.autograd.grad(mass, delta)
            formula = 1 / (1 + m ** (1 - gamma))
            assert math.isclose(mass.item(), formula, rel_tol=1e-12)
            assert math.isclose(grad.item(), beta * formula * (1 - formula), rel_tol=1e-12, abs_tol=1e-11)
            rows.append(dict(n=n, gamma=gamma, mass=mass.item(), gradient=grad.item()))
    return rows


def depth_check():
    rows = []
    for causal in (False, True):
        for n in (32, 128):
            for d in (4, 24):
                torch.manual_seed(707)
                model = DeepAttention(causal).double()
                values, marks, targets, ix = sample(generator(709), 1, n, d)
                x = model.encode(values, marks).detach().requires_grad_()
                middle = model.first(x)
                terminal, _ = Attention.from_embeddings(model, middle)
                loss = F.cross_entropy(terminal, targets)
                adjoint, = torch.autograd.grad(loss, middle, retain_graph=True)
                full, = torch.autograd.grad(loss, x, retain_graph=True)
                source = ix.item()
                parts = []
                for positions in ([source], [n], [j for j in range(n) if j != source]):
                    cotangent = torch.zeros_like(adjoint)
                    cotangent[:, positions] = adjoint[:, positions]
                    result, = torch.autograd.grad(middle, x, cotangent, retain_graph=True)
                    parts.append(result[0, source])
                torch.testing.assert_close(sum(parts), full[0, source], atol=1e-14, rtol=1e-12)
                rows.append(dict(causal=causal, n=n, d=d, total=full[0, source].norm().item(),
                                 via_source=parts[0].norm().item(), via_query=parts[1].norm().item(),
                                 via_others=parts[2].norm().item()))

    return rows


def controls():
    torch.manual_seed(707)
    model = Attention("none").double()
    rows = []
    for d in (4, 24):
        short = sample(generator(713), 12, 32, d)
        long = sample(generator(713), 12, 128, d)
        assert torch.equal(short[0], long[0][:, -32:])
        assert torch.equal(short[1], long[1][:, -32:])
        assert torch.equal(short[2], long[2])
        original = model(short[0], short[1])
        shuffled = torch.randperm(32, generator=generator(716))
        torch.testing.assert_close(original, model(short[0][:, shuffled], short[1][:, shuffled]),
                                   atol=1e-14, rtol=1e-12)
        x = model.encode(long[0], long[1]).detach().requires_grad_()
        q = model.query(model.norm(x[:, -1:])).reshape(-1, 1, 2, WIDTH//2).transpose(1, 2)
        k = model.key(model.norm(x)).reshape(-1, 129, 2, WIDTH//2).transpose(1, 2)
        v = model.value(model.norm(x)).reshape(-1, 129, 2, WIDTH//2).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(WIDTH//2)
        logits[..., :96] = -torch.inf
        h = x[:, -1] + model.out((logits.softmax(-1) @ v).reshape(-1, WIDTH))
        masked = model.readout(h + model.ff(h))
        torch.testing.assert_close(original, masked, atol=1e-14, rtol=1e-12)
        g, = torch.autograd.grad(masked.square().sum(), x)
        assert torch.count_nonzero(g[:, :96]) == 0
        rows.append(dict(d=d, max_error=(original - masked).abs().max().item()))
    return rows


def score_controls():
    rows = []
    for d in (4, 24):
        n = 128
        data = sample(generator(715), 16, n, d)
        beta = math.log(n + 1) / math.log(33)
        outputs, gradients = {}, {}
        for arm in ("base", "logn", "sharpen_only", "score_backward"):
            torch.manual_seed(717)
            model = model_for(Run(arm, "sgd", n, d, 717, 0.4)).double()
            outputs[arm] = model(*data[:2])
            variables = (model.query.weight, model.key.weight, model.value.weight,
                         model.readout.weight)
            gradients[arm] = torch.autograd.grad(F.cross_entropy(outputs[arm], data[2]), variables)
        for changed, reference, factor in (("score_backward", "base", beta),
                                           ("sharpen_only", "logn", 1 / beta)):
            torch.testing.assert_close(outputs[changed], outputs[reference], atol=0, rtol=0)
            for i, (actual, original) in enumerate(zip(gradients[changed], gradients[reference])):
                torch.testing.assert_close(actual, original * (factor if i < 2 else 1),
                                           atol=1e-14, rtol=1e-12)
            rows.append(dict(d=d, arm=changed, factor=factor))
    return rows


def calculate():
    torch.set_num_threads(1)
    return dict(attention=attention_check(), lstm=lstm_check(), critical=critical_check(),
                scalar=scalar_control(), deep=depth_check(), init=first_steps(), masked=controls(), score=score_controls())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "baseline", *CORE, *EXTRA, "core", "all"))
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 15))
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.out / "runs.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS runs (phase TEXT, name TEXT, data TEXT, PRIMARY KEY(phase,name))")
    stages = {"core": CORE, "all": CORE + EXTRA}.get(args.stage, (args.stage,))
    with ProcessPoolExecutor(args.jobs) as pool:
        for stage in stages:
            run_stage(db, pool, stage)
    db.close()


if __name__ == "__main__":
    main()
