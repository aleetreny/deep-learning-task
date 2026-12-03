"""English versions of the figures (same data as plot_final.py), written to results/final/en/."""
import json
import os

from final_experiment import OUT, TEST, Run

os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator
import numpy as np

ADAM, SGD = "#155d84", "#a34821"
COLORS = (ADAM, SGD)
OPT = ("adam", "sgd")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "pdf.fonttype": 42, "savefig.facecolor": "white"})


def save(fig, stem):
    for ext in ("pdf", "png"):
        (OUT / "en").mkdir(exist_ok=True); fig.savefig(OUT / "en" / f"{stem}.{ext}", dpi=180)
    plt.close(fig)


def events(arm, opt, n, d, rates):
    lr = rates[f"{arm}|{opt}|{n}|{d}"]
    return [json.loads((OUT / "test" / f"{Run(arm, opt, n, d, seed, lr).name}.json").read_text())
            for seed in TEST]


def survival(ax, rows, color, style, label):
    end = rows[0]["curve"][-1][0]
    grid = sorted({0, end, *(r["time"] for r in rows if r["event"])})
    levels = [sum(not r["event"] or r["time"] > x for r in rows) / len(rows) for x in grid]
    ax.step(grid, levels, where="post", label=label, color=color, linestyle=style, lw=1.8)
    if levels[-1] > 0:
        ax.plot(end, levels[-1], "+", ms=8, clip_on=False, color=color)


def learning(summary):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.5), sharex=True, sharey=True, layout="constrained")
    for col, opt in enumerate(OPT):
        for row, (arm, title) in enumerate((("base", "Attention, no positions"), ("lstm", "Standard and chrono LSTM"))):
            ax = axes[row, col]
            for n, color in ((32, ADAM), (128, SGD)):
                for d, style in ((4, "-"), (24, "--")):
                    survival(ax, events(arm, opt, n, d, summary["rates"]), color, style, f"n={n}, d={d}")
            if row == 1:
                for n, color in ((32, ADAM), (128, SGD)):
                    survival(ax, events("chrono", opt, n, 24, summary["rates"]), color, ":", f"Chrono, n={n}")
            ax.set(title=f"{title} · {opt.upper()}", xlim=(0, 1015), ylim=(-0.04, 1.04),
                   xticks=(0, 250, 500, 750, 1000))
            ax.grid(alpha=0.23)
    handles = [Line2D([], [], color=c, lw=2, label=f"n={n}") for c, n in ((ADAM, 32), (SGD, 128))]
    handles += [Line2D([], [], color="#52565b", lw=2, ls=ls, label=label) for ls, label in
                (("-", "d=4"), ("--", "d=24"), (":", "Chrono, d=24"))]
    handles.append(Line2D([], [], color="#52565b", marker="+", lw=0, label="Censored"))
    fig.legend(handles=handles, loc="outside upper center", ncol=6, frameon=False)
    fig.supxlabel("Updates (learning rate tuned per condition)")
    fig.supylabel("Fraction not yet at 90% (twice in a row)")
    save(fig, "fig1_aprendizaje")


def interventions(summary, theory):
    fig, (left, right) = plt.subplots(1, 2, width_ratios=[1, 1.65], figsize=(9.6, 4.7), layout="constrained")
    data = theory["init"]
    for i, (opt, color) in enumerate(zip(OPT, COLORS)):
        seed_ratios = {}
        for n in (32, 128):
            seed_ratios[n] = np.asarray([r["update"] for r in data if (r["opt"], r["arm"], r["n"]) == (opt,"base",n)])
        ratio = seed_ratios[128] / seed_ratios[32]
        left.scatter(np.full(len(TEST), i), ratio, color=color, alpha=0.45, s=16)
        left.plot(i, ratio.mean(), "_", color=color, ms=17, mew=2.3)
    left.axhline(1, color="0.35", ls="--", lw=0.9)
    left.axhline(33/129, color="0.35", ls=":", lw=0.9)
    left.set(xticks=(0,1), xticklabels=("Adam", "SGD"), xlim=(-0.6,1.6), ylim=(0,1.16),
             ylabel="Marker update norm, long / short", title="A   First step on the marker")
    left.grid(axis="y", alpha=0.2)
    pairs = [("fixed_marker", "Marker grad boosted, long"), ("fixed_marker_down", "Marker grad shrunk, short"),
             ("fixed_logn", "Full log-n temperature"), ("fixed_sharpen_only", "Forward only"),
             ("fixed_score_backward", "Q/K derivative only")]
    for ymax, (key, _) in enumerate(pairs):
        for opt, color, offset in zip(OPT, COLORS, (-0.13, 0.13)):
            v = summary["contrasts"][opt][key]
            right.scatter(v["diff"], np.full(len(TEST), ymax + offset), color=color, alpha=0.20, s=12)
            right.plot([v["lo"], v["hi"]], [ymax+offset]*2, color=color, lw=1.4)
            right.plot(v["mean"], ymax+offset, "o", color=color, ms=4.4, label=opt.upper() if ymax == 0 else None)
    right.axvline(0, color="0.35", ls="--", lw=0.9)
    right.set(yticks=range(len(pairs)), yticklabels=[label for _, label in pairs],
              ylim=(len(pairs)-0.55, -0.55), xlabel="Change in restricted mean steps vs baseline",
              title="B   Interventions at fixed rate")
    right.grid(axis="x", alpha=0.2)
    right.legend(loc="lower right", frameon=False)
    save(fig, "fig2_intervenciones")


def checks(summary, theory):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.2), layout="constrained")
    for opt, color in zip(OPT, COLORS):
        data = [r for r in theory["scalar"] if r["optimizer"] == opt]
        left.plot([r["n"] for r in data], [r["steps"] for r in data], "o-", color=color, label=opt.upper())
    left.set(xscale="log", yscale="log", title="A   One trainable margin", xlabel="Number of keys",
             ylabel="Steps to put half the mass on the target")
    ns = sorted({r["n"] for r in theory["scalar"]})
    left.set_xticks(ns, labels=[str(n) for n in ns])
    left.xaxis.set_minor_locator(NullLocator())
    left.xaxis.set_minor_formatter(NullFormatter())
    left.legend(frameon=False)
    left.grid(alpha=0.2)

    variants = ("none", "absolute", "sinusoidal", "rope", "alibi", "causal2", "global2")
    labels = ("No positions", "Learned absolute", "Sinusoidal", "RoPE", "ALiBi", "2 causal layers", "2 global layers")
    for j, model in enumerate(variants):
        source = "grid" if model == "none" else "position"
        points = np.asarray([summary["cells"][source][f"{model}|adam|{n}|{d}"]["accuracy"]
                             for n in (32, 128) for d in (4, 24)])
        for i, (label, color) in enumerate(zip(("Trained distance", "New distance", "No marker"),
                                               ("#242b31", ADAM, SGD))):
            right.scatter(points[:,i] * 100, np.full(len(points), j + (i-1)*0.19),
                          color=color, alpha=0.32, s=13)
            right.plot(points[:,i].mean() * 100, j + (i-1)*0.19, "|", color=color,
                       ms=8, mew=2, label=label if j == 0 else None)
    right.axvline(12.5, color="0.45", ls=":", lw=0.9)
    right.set(yticks=range(len(variants)), yticklabels=labels, ylim=(len(variants)-0.6, -0.6),
              xlim=(0,105), xlabel="Test accuracy (%), Adam", title="B   Moving or removing the marker")
    right.grid(axis="x", alpha=0.2)
    right.legend(loc="lower center", bbox_to_anchor=(0.54,-0.30), ncol=3, frameon=False, fontsize=8)
    save(fig, "fig3_controles")


if __name__ == "__main__":
    metrics = json.loads((OUT / "summary.json").read_text())
    theory = json.loads((OUT / "theory.json").read_text())
    learning(metrics)
    interventions(metrics, theory)
    checks(metrics, theory)
