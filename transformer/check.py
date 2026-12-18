"""Check the saved runs and calculate paired differences."""
import argparse
import gzip
import json
import math
import sqlite3
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

import run
from run import TEST, TUNE, EVERY, THRESHOLD


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def events(curve, threshold):
    t = next((q[0] for p, q in zip(curve, curve[1:]) if min(p[1], q[1]) >= threshold), None)
    return (curve[-1][0], False) if t is None else (t, True)


def load_runs(phase, runs, found):
    paths = {r.name: r for r in runs}
    require(paths.keys() == found.keys(), f"{phase}: missing {sorted(paths.keys()-found.keys())[:6]}, "
            f"unexpected {sorted(found.keys()-paths.keys())[:6]}")
    rows = {}
    for name, cfg in paths.items():
        raw = found[name]
        require(raw["config"] == asdict(cfg), f"{phase}/{name}: configuration mismatch")
        extension = phase in run.EXTRA
        if extension:
            curve = [(x["step"], x["val_accuracy"], x["val_loss"]) for x in raw["curve"]]
            summary = raw["summary"]
            require(all(summary[k] == v for k, v in asdict(cfg).items()), f"{name}: summary config")
            accuracy = [summary[f"test_{k}"] for k in ("matched", "new_distance", "no_marker")]
            require(summary["val_accuracy"] == curve[-1][1], f"{name}: final validation accuracy")
            observed = summary["observed_step"], summary["event"]
            policy = cfg.model, cfg.optimizer
        else:
            curve = raw["curve"]
            require(("test" in raw) == (phase != "tune"), f"{name}: split mismatch")
            accuracy = raw["test"][:1] if phase != "tune" else []
            loss = raw["test"][1] if phase != "tune" else 0
            require(math.isfinite(loss) and loss >= 0, f"{name}: invalid test loss")
            observed = raw["time"], raw["event"]
            policy = cfg.arm, cfg.opt
        delta = cfg.every if extension else EVERY
        require([x[0] for x in curve] == list(range(0, cfg.steps+1, delta)),
                f"{name}: unexpected check schedule")
        require(all(0 <= x[1] <= 1 and math.isfinite(x[2]) and x[2] >= 0 for x in curve),
                f"{name}: invalid validation metrics")
        require(all(0 <= x <= 1 for x in accuracy), f"{name}: invalid test accuracy")
        require(events(curve, THRESHOLD) == observed, f"{name}: threshold event mismatch")
        key = (*policy, cfg.n, cfg.d, cfg.seed, cfg.lr)
        rows[key] = dict(curve=curve, time=observed[0], event=observed[1], accuracy=accuracy,
                         t80=events(curve, 0.80)[0], t95=events(curve, 0.95)[0])
    return rows


def by_seed(rows):
    cases = {}
    for (*cell, seed, _), row in rows.items():
        cases.setdefault(tuple(cell), {})[seed] = row
    for case, runs in cases.items():
        require(tuple(sorted(runs)) == TEST, f"{case}: missing held-out seed")
    return cases


def stats(diffs):
    rng = np.random.default_rng(10167)
    values = np.array(diffs)
    dist = values[rng.integers(len(values), size=(20_000, len(values)))].mean(axis=1)
    return dict(mean=float(values.mean()), lo=float(np.quantile(dist, 0.025)),
                hi=float(np.quantile(dist, 0.975)), median=float(np.median(values)), diff=diffs)


def paired(cases, pairs):
    return stats([mean(cases[a][seed]["time"] - cases[b][seed]["time"] for a, b in pairs)
                  for seed in TEST])


def length(cases, arm, opt, ds):
    return paired(cases, [((arm, opt, 128, d), (arm, opt, 32, d)) for d in ds])


def distance(cases, arm, opt, ns):
    return paired(cases, [((arm, opt, n, 24), (arm, opt, n, 4)) for n in ns])


def summarize(cases):
    stats_by_cell = {}
    for cell, seed_rows in cases.items():
        rows = list(seed_rows.values())
        stats_by_cell["|".join(map(str, cell))] = dict(
            time=mean(x["time"] for x in rows), events=sum(x["event"] for x in rows),
            accuracy=[mean(x["accuracy"][i] for x in rows) for i in range(len(rows[0]["accuracy"]))],
            t80=mean(x["t80"] for x in rows), t95=mean(x["t95"] for x in rows),
            seed_times=[seed_rows[s]["time"] for s in TEST])
    return stats_by_cell


def fmt(x, decimals=1):
    return f"{x:.{decimals}f}".replace("-", "−")


def contrast(stats):
    lo = math.floor(round(10 * stats["lo"], 10)) / 10
    hi = math.ceil(round(10 * stats["hi"], 10)) / 10
    return f"{fmt(stats['mean'])} [{fmt(lo)}, {fmt(hi)}]"


def audit(out, extensions, replay):
    """Compare all curves with the reference, ignoring wall time."""
    require(set(TUNE).isdisjoint(TEST), "Tuning and evaluation seeds overlap")
    db = sqlite3.connect((out / "runs.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    with gzip.open(run.RESULTS / "reference.json.gz", "rt") as f:
        reference = json.load(f)
    tuning = run.read_runs(db, "tune")
    phases, counts, mismatches = {}, {}, []
    for phase in run.CORE + (run.EXTRA if extensions else ()):
        if phase == "theory":
            continue
        configs = run.runs_for(phase, tuning)
        found = run.read_runs(db, phase)
        rows = load_runs(phase, configs, found)
        counts[phase] = len(rows)
        if phase != "tune":
            phases[phase] = by_seed(rows)
        for name, row in found.items():
            if phase in run.EXTRA:
                row["summary"].pop("seconds")
            if row != reference[phase].get(name):
                mismatches.append(f"{phase}/{name}")
        print(f"{phase}: {len(rows)} runs")
    theory = run.read_runs(db, "theory")["checks"]
    db.close()
    compare_theory(theory, reference["theory"])
    if replay:
        compare_theory(run.calculate(), reference["theory"])
        for arm, opt in (("base", "sgd"), ("base", "adam"), ("recall", "sgd")):
            cfg = next(r for r in run.runs_for("test", tuning) if r.arm == arm and r.opt == opt and r.n == 128)
            row = json.loads(json.dumps(run.execute(cfg, "test")))
            require(row == reference["test"][cfg.name], f"Replay mismatch: {cfg.name}")
        print("Theory and three training replays match")
    rates = {"|".join(map(str, k)): lr for k, lr in run.selected_rates(tuning).items()}
    return phases, counts, mismatches, theory["init"], rates


def compare_theory(theory, original):
    require(theory.keys() == original.keys(), "Theory groups differ")
    for group, expected in original.items():
        for calculated, saved in zip(theory[group], expected, strict=True):
            require(calculated.keys() == saved.keys(), f"Theory keys differ: {group}")
            for key, value in saved.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(calculated[key], value, rtol=1e-9, atol=1e-13)
                else:
                    require(calculated[key] == value, f"Theory differs: {group}/{key}")


def analyse(phases):
    fixed = phases["fixed"]
    tests = phases["test"]
    interventions = fixed | phases["reverse"] | phases["mechanisms"]
    ds = run.DISTANCES
    contrasts = {}
    for opt in run.OPTIMIZERS:
        row = contrasts[opt] = {}
        for name, cases in (("fixed", fixed), ("tuned", tests)):
            row[f"{name}_length"] = length(cases, "base", opt, ds)
            row[f"{name}_distance"] = distance(cases, "base", opt, run.LENGTHS)
            for d in ds:
                row[f"{name}_length_d{d}"] = length(cases, "base", opt, [d])
        for arm in ("marker", "marker_down", "logn", "sharpen_only", "score_backward"):
            n = 32 if arm == "marker_down" else 128
            pairs = [((arm, opt, n, d), ("base", opt, n, d)) for d in ds]
            row[arm] = paired(interventions, pairs)
        row["recall_length"] = length(tests, "recall", opt, [0])
        if "grid" in phases:
            row["grid_length"] = length(phases["grid"], "none", opt, (4, 12, 24))
            row["grid_distance"] = distance(phases["grid"], "none", opt, (32, 64, 128))
    for policy in ("fixed", "tuned"):
        name = f"{policy}_length"
        contrasts.setdefault("sgd_minus_adam", {})[name] = stats([
            s - a for s, a in zip(contrasts["sgd"][name]["diff"],
                                  contrasts["adam"][name]["diff"], strict=True)])
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=run.RESULTS)
    parser.add_argument("--extensions", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    phases, counts, mismatches, init, rates = audit(out, args.extensions, args.replay)
    contrasts = analyse(phases)
    summary = {"rates": rates, "counts": counts, "reference_differences": mismatches, "contrasts": contrasts,
               "cells": {key: summarize(data) for key, data in phases.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    pd.DataFrame([
        dict(optimiser=opt, contrast=name, mean=value["mean"], lo=value["lo"], hi=value["hi"])
        for opt, effects in contrasts.items() for name, value in effects.items()
    ]).to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(init).to_csv(out / "gradients.csv", index=False)
    pd.DataFrame([
        dict(phase=phase, arm=arm, opt=opt, n=n, d=d, seed=seed,
             time=rec["time"], event=rec["event"], test_accuracy=rec["accuracy"][0])
        for phase, cases in phases.items()
        for (arm, opt, n, d), records in cases.items()
        for seed, rec in records.items()
    ]).to_csv(out / "runs.csv", index=False)
    for name, values in contrasts.items():
        print(name, "fixed:", contrast(values["fixed_length"]),
              "tuned:", contrast(values["tuned_length"]))
    if mismatches:
        raise SystemExit(f"{len(mismatches)} runs differ from the reference. See {out / 'summary.json'}.")
    print(f"OK: {sum(counts.values())} local runs match (excluding extension wall times).")


if __name__ == "__main__":
    main()
