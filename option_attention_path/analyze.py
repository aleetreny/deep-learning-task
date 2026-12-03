"""Audit saved runs, calculate censored contrasts, and render report figures."""
import csv
import itertools
import json
import os
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
os.environ.setdefault("MPLCONFIGDIR", str(RESULTS / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment import THRESHOLD, make_runs

LABELS = dict(none="Sin posición", lstm="LSTM", logn="Escala log",
              alibi="ALiBi", rope="RoPE", absolute="Absoluta", causal2="Causal (2 capas)",
              forget2="LSTM (+2 olvido)")
OPTIMIZERS = ("adam", "sgd")
COLORS = {4: "#2c668b", 12: "#8b5729", 24: "#8c365a"}


def event_time(curve, threshold):
    for p, q in zip(curve, curve[1:]):
        if p["val_accuracy"] >= threshold and q["val_accuracy"] >= threshold:
            return q["step"], True
    return curve[-1]["step"], False


def load(directory, configs=None):
    items = []
    for path in sorted((RESULTS / directory).glob("*.json")):
        data = json.loads(path.read_text())
        row = dict(data["summary"])
        assert all(row[k] == v for k, v in data["config"].items()), path
        assert [x["step"] for x in data["curve"]] == list(range(0, row["steps"] + 1, row["every"])), path
        assert event_time(data["curve"], THRESHOLD) == (row["observed_step"], row["event"]), path
        for threshold in (80, 95):
            row[f"step{threshold}"], row[f"event{threshold}"] = event_time(data["curve"], threshold / 100)
        row.update({f"init_{k}": v for k, v in data["diagnostics"][0].items() if k != "step"})
        row["curve"] = data["curve"]
        items.append(row)
    if configs is not None:
        expected = {tuple(asdict(config).values()) for config in configs}
        keys = asdict(configs[0])
        assert expected == {tuple(row[k] for k in keys) for row in items}
        assert len(expected) == len(items)
    return items


def by(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def save_csv(name, rows):
    with (RESULTS / name).open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    cells = []
    for (model, opt, n, d), group in sorted(by(rows, "model", "optimizer", "n", "d").items()):
        times = [x["observed_step"] for x in group]
        observed = sorted(x["observed_step"] for x in group if x["event"])
        third = (len(group) + 1) // 2
        cells.append(dict(model=model, optimizer=opt, n=n, d=d, seeds=len(group),
                          events=len(observed), rmst=np.mean(times), sd_capped=np.std(times, ddof=1),
                          km_median=observed[third - 1] if len(observed) >= third else "",
                          min_capped=min(times), max_capped=max(times),
                          events80=sum(x["event80"] for x in group),
                          events95=sum(x["event95"] for x in group),
                          rmst80=np.mean([x["step80"] for x in group]),
                          rmst95=np.mean([x["step95"] for x in group]),
                          mean_val=np.mean([x["val_accuracy"] for x in group]),
                          mean_matched=np.mean([x["test_matched"] for x in group]),
                          mean_new_distance=np.mean([x["test_new_distance"] for x in group]),
                          mean_no_marker=np.mean([x["test_no_marker"] for x in group]),
                          init_gradient=np.mean([x["init_gradient_target"] for x in group]),
                          init_attention=np.mean([x["init_attention_target"] for x in group])
                          if "init_attention_target" in group[0] else "",
                          init_entropy=np.mean([x["init_attention_entropy"] for x in group])
                          if "init_attention_entropy" in group[0] else ""))
    return cells


def make_contrasts(rows):
    lookup = {(x["model"], x["optimizer"], x["n"], x["d"], x["seed"]): x for x in rows}
    seeds = sorted({x["seed"] for x in rows})
    boot = np.array(list(itertools.product(range(len(seeds)), repeat=len(seeds))))
    out = []

    def add(name, opt, evaluations):
        def differences(key):
            return np.array([np.mean([lookup[(*lhs, seed)][key] - lookup[(*rhs, seed)][key]
                                      for lhs, rhs in evaluations]) for seed in seeds])
        diffs = differences("observed_step")
        interval = np.quantile(diffs[boot].mean(axis=1), [0.025, 0.975])
        out.append(dict(contrast=name, optimizer=opt, paired_seeds=len(seeds),
                        cells_averaged=len(evaluations), delta_rmst=diffs.mean(),
                        seed_sd=diffs.std(ddof=1),
                        bootstrap_lo=interval[0], bootstrap_hi=interval[1],
                        paired_deltas=json.dumps(diffs.tolist()),
                        delta_rmst80=differences("step80").mean(),
                        delta_rmst95=differences("step95").mean()))

    for opt in OPTIMIZERS:
        for model in ("none", "lstm", "causal2", "forget2"):
            if (model, opt, 32, 4, seeds[0]) not in lookup:
                continue
            ds = (4, 12, 24) if model in ("none", "lstm") else (4, 24)
            ns = (32, 64, 128) if model in ("none", "lstm") else (32, 128)
            length = [((model, opt, 128, d), (model, opt, 32, d)) for d in ds]
            distance = [((model, opt, n, 24), (model, opt, n, 4)) for n in ns]
            for tag, evals in (("n", length), ("d", distance)):
                add(f"{model} delta_{tag} macro", opt, evals)
                for lhs, rhs in evals:
                    add(f"{model} delta_{tag} at {'d=' + str(lhs[3]) if tag == 'n' else 'n=' + str(lhs[2])}",
                        opt, [(lhs, rhs)])
        for n in (32, 64, 128):
            pairs = [(("logn", opt, n, d), ("none", opt, n, d)) for d in (4, 12, 24)]
            add(f"logn - none at n={n}", opt, pairs)
        for altered, base in (("forget2", "lstm"), ("causal2", "none")):
            if (altered, opt, 32, 4, seeds[0]) not in lookup:
                continue
            for n, d in itertools.product((32, 128), (4, 24)):
                add(f"{altered} - {base} at n={n} d={d}", opt,
                    [((altered, opt, n, d), (base, opt, n, d))])
    return out


def save_figure(fig, name):
    for extension in ("pdf", "png"):
        fig.savefig(RESULTS / f"{name}.{extension}", dpi=175)
    plt.close(fig)


def plot_survival(rows):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True, layout="constrained")
    for i, model in enumerate(("none", "lstm")):
        for j, n in enumerate((32, 64, 128)):
            ax = axes[i, j]
            for d, color in COLORS.items():
                for opt, style in (("adam", "-"), ("sgd", "--")):
                    group = [x for x in rows if (x["model"], x["optimizer"], x["n"], x["d"]) ==
                             (model, opt, n, d)]
                    horizon = group[0]["steps"]
                    events = sorted({x["observed_step"] for x in group if x["event"]})
                    x_grid = sorted(set([0, horizon, *events]))
                    y_grid = [np.mean([not x["event"] or x["observed_step"] > t for x in group])
                              for t in x_grid]
                    ax.step(x_grid, y_grid, color=color, linestyle=style, where="post",
                            label=f"d={d} · {opt.upper()}")
                    if y_grid[-1] > 0:
                        ax.plot(horizon, y_grid[-1], "+", color=color, clip_on=False)
            ax.set_title(f"{LABELS[model]} · n={n}")
            ax.grid(alpha=0.2)
            ax.set(xlim=(0, 1600), ylim=(-0.04, 1.04), xticks=(0, 400, 800, 1200, 1600))
    axes[0, 0].legend(ncol=2, fontsize=7, frameon=False, loc="center right")
    fig.supylabel("Fracción de semillas que aún no alcanza el umbral")
    fig.supxlabel("Actualizaciones (+ censura administrativa)")
    save_figure(fig, "fig1_censura")


def plot_gradients(cells):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    for (ax, model, x, grouping) in zip(axes, ("none", "lstm"), ("n", "d"), ("d", "n")):
        labels = sorted({row[grouping] for row in cells if row["model"] == model})
        for label, color in zip(labels, COLORS.values()):
            group = [r for r in cells if r["model"] == model and r["optimizer"] == "adam" and
                     r[grouping] == label]
            ax.plot([r[x] for r in group], [r["init_gradient"] for r in group],
                    "o-", label=f"{grouping}={label}", color=color, alpha=0.85)
        if model == "none":
            base = group[0]["init_gradient"]
            ax.plot([32, 64, 128], base * 33 / np.array([33, 65, 129]), "k:",
                    label="Referencia ∝ 1/(n+1)")
            ax.set_yscale("log")
        else:
            ax.set_yscale("log")
        ticks = (32, 64, 128) if x == "n" else (4, 12, 24)
        ax.set(title=LABELS[model], xlabel=x, xticks=ticks,
               ylabel="Norma media del gradiente inicial")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, frameon=False)
    save_figure(fig, "fig2_gradiente")


def plot_transfer(rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), sharex=True, sharey=True, layout="constrained")
    models = ("none", "logn", "absolute", "rope", "alibi", "lstm")
    measures = (("test_matched", "Distancia de entrenamiento", "#2c668b"),
                ("test_new_distance", "Distancia nueva", "#936024"),
                ("test_no_marker", "Sin marca", "#8c365a"))
    for ax, opt in zip(axes, OPTIMIZERS):
        for i, model in enumerate(models):
            group = [r for r in rows if r["model"] == model and r["optimizer"] == opt]
            for offset, (key, label, color) in enumerate(measures):
                seed_means = [np.mean([r[key] for r in seed]) for seed in by(group, "seed").values()]
                x = i + 0.23 * (offset - 1)
                ax.scatter([x] * len(seed_means), seed_means, color=color, s=9, alpha=0.55)
                ax.plot(x, np.mean(seed_means), "_", color=color, ms=10,
                        label=label if i == 0 else None)
        ax.axhline(1 / 8, color="0.4", linestyle=":", linewidth=0.8)
        ax.set(xticks=range(len(models)), xticklabels=[LABELS[m] for m in models],
               ylim=(0, 1.05), title=opt.upper())
        ax.tick_params(axis="x", labelrotation=30)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=8, frameon=False)
    fig.supylabel("Exactitud final de prueba")
    save_figure(fig, "fig3_transferencia")


def plot_temperature(rows):
    fig, ax = plt.subplots(figsize=(6.5, 3.4), layout="constrained")
    settings = (("none", "sgd", "-", "#8c365a", "SGD · estándar"),
                ("logn", "sgd", "--", "#8c365a", "SGD · escala log"),
                ("none", "adam", "-", "#2c668b", "Adam · estándar"),
                ("logn", "adam", "--", "#2c668b", "Adam · escala log"))
    lengths = (32, 64, 128)
    for model, opt, style, color, label in settings:
        means = [np.mean([r["observed_step"] for r in rows
                         if (r["model"], r["optimizer"], r["n"]) == (model, opt, n)])
                 for n in lengths]
        ax.plot(lengths, means, linestyle=style, marker="o" if style == "-" else "s",
                color=color, linewidth=2, label=label)
    ax.set(xlabel="Longitud del contexto (tokens antes de la consulta)",
           ylabel="Media de pasos al 90%", xticks=lengths, ylim=(0, 485))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    save_figure(fig, "fig4_temperatura")


if __name__ == "__main__":
    main = load("main", make_runs("main", ROOT / "design.json"))
    pilot = load("pilot", make_runs("pilot", ROOT / "design.json"))
    design = json.loads((ROOT / "design.json").read_text())
    assert len(pilot) == 16
    for model, family in (("none", "attention"), ("lstm", "lstm")):
        for opt in OPTIMIZERS:
            options = by([r for r in pilot if r["model"] == model and r["optimizer"] == opt], "lr")
            chosen = min((sum(r["observed_step"] for r in rows),
                          -sum(r["val_accuracy"] for r in rows), lr)
                         for (lr,), rows in options.items())[2]
            assert chosen == design["rates"][family][opt]
    sensitivity = load("sensitivity")
    assert len(sensitivity) == 80
    assert all(len(group) == 5 for group in by(sensitivity, "model", "optimizer", "n", "d").values())
    rate = load("rate_sensitivity")
    assert len(rate) == 20
    save_csv("rate_cells.csv", summarize(rate))
    cells = summarize(main + sensitivity)
    save_csv("cells.csv", cells)
    save_csv("contrasts.csv", make_contrasts(main + sensitivity))
    plot_survival(main)
    plot_gradients(cells)
    plot_transfer(main)
    plot_temperature(main)
