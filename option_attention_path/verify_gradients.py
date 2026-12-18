"""Check the two path-specific Jacobians and a first-step optimizer control."""
import argparse
import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from experiment import BATCH, Run, build_model, generator, sample, train

DTYPE = torch.float64
RESULTS = Path(__file__).parent / "results"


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
            # Keep the entire multiset and target fixed across distance.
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


def optimizer_check():
    rows = []
    for seed in range(201, 206):
        torch.manual_seed(seed)
        initial = build_model("none").double()
        for n in (32, 128):
            xs, marks, y, _ = sample(generator(100_000 + seed), BATCH, n, 12)
            for name, optimizer, lr in (("sgd", torch.optim.SGD, 0.4),
                                        ("adam", torch.optim.Adam, 0.01)):
                for scale in (1.0, 0.25):
                    model = deepcopy(initial)
                    opt = optimizer(model.parameters(), lr=lr)
                    F.cross_entropy(model(xs, marks), y).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    for p in model.parameters():
                        p.grad.mul_(scale)
                    marker_before = model.embed.marker.detach().clone()
                    key_before = model.key.weight.detach().clone()
                    grad_marker = model.embed.marker.grad.norm().item()
                    grad_key = model.key.weight.grad.norm().item()
                    opt.step()
                    rows.append({"seed": seed, "n": n, "optimizer": name, "scale": scale,
                                 "grad_marker": grad_marker, "grad_key": grad_key,
                                 "update_marker": (model.embed.marker - marker_before).norm().item(),
                                 "update_key": (model.key.weight - key_before).norm().item()})
    return rows


def write_csv(name, rows):
    with (RESULTS / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay():
    torch.manual_seed(201)
    model = build_model("none").double()
    lengths = (32, 64, 128)
    longer, longer_marks, longer_labels, _ = sample(generator(678), 64, 128, 4)
    for n in lengths:
        tokens, marks, labels, _ = sample(generator(678), 64, n, 4)
        permutation = torch.randperm(n, generator=generator(679))
        torch.testing.assert_close(model(tokens, marks),
                                   model(tokens[:, permutation], marks[:, permutation]),
                                   atol=1e-13, rtol=1e-12)
        assert torch.equal(tokens, longer[:, -n:])
        assert torch.equal(marks, longer_marks[:, -n:])
        assert torch.equal(labels, longer_labels)

    run = Run("none", "sgd", 128, 12, 201, 0.4, 1600)
    filename = f"{run.name}.json"
    expected = json.loads((RESULTS / "main" / filename).read_text())
    with TemporaryDirectory(dir=RESULTS) as temporary:
        directory = Path(temporary)
        train(run, directory, True)
        actual = json.loads((directory / filename).read_text())
    for payload in (expected, actual):
        del payload["summary"]["seconds"]
    assert actual == expected
    evidence = dict(permutation_lengths=lengths, suffix_lengths=lengths,
                    reproduced_run=run.name,
                    verified_fields=["config", "summary excluding wall seconds", "curve", "diagnostics"])
    (RESULTS / "verification.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="retrain and compare a saved main run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    write_csv("jacobian_attention.csv", attention_check())
    write_csv("jacobian_lstm.csv", lstm_check())
    write_csv("optimizer_first_step.csv", optimizer_check())
    if args.replay:
        replay()
