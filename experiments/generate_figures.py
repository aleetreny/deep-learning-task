"""
Generate publication-grade vector PDF figures for the COMP0090 Springer LNCS paper
(and a clean monochrome version for the plain black-and-white Group Proposal)
strictly from persisted CSVs in experiments/final_option2/ and real MiraBest cutouts.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from MiraBest import MBFRConfident

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_FIGS = os.path.join(ROOT, "paper", "figures")
OUT_PROP = os.path.join(ROOT, "proposal")
FINAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_option2")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
})

C_FLAT = "#C0392B"    # rust red
C_GAP  = "#B9770E"    # deeper amber for higher contrast
C_G6   = "#6C3483"    # muted plum
C_ORB  = "#1F618D"    # steel blue (OrbitPerm control)
C_RAD  = "#1E8449"    # deep green
C_VAN  = "#2E4053"    # ink slate
C_S1   = "#2874A6"    # stride-1 blue


def make_fig1_morphology_and_layer_audit():
    tr_ds = MBFRConfident("data/mirabest", train=True, download=False)
    imgs = tr_ds.data[:, :, :, 0]
    lbls = np.array(tr_ds.targets)

    fri_idx = np.where(lbls == 0)[0]
    frii_idx = np.where(lbls == 1)[0]
    im_fri = imgs[fri_idx[4]]
    im_frii = imgs[frii_idx[189]]

    df_layers = pd.read_csv(os.path.join(FINAL_DIR, "final_2a_layer_audit.csv"))

    fig = plt.figure(figsize=(7.2, 2.45))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.08, 2.42], wspace=0.28)
    left_gs = outer[0].subgridspec(1, 2, wspace=0.22)

    for ax_idx, (im, title) in enumerate([
        (im_fri, "(a) FRI\n(edge-darkened)"),
        (im_frii, "(b) FRII\n(edge-brightened)"),
    ]):
        ax = fig.add_subplot(left_gs[0, ax_idx])
        ax.imshow(np.log1p(im.astype(np.float32)), cmap="inferno", origin="lower")
        c = (im.shape[0] - 1) / 2.0
        for r in np.linspace(0, c, 6)[1:]:
            ax.add_patch(Circle((c, c), r, fill=False, edgecolor="#FFFFFF", lw=0.62, ls="--", alpha=0.75))
        ax.set_title(title, fontsize=7.8, fontweight="bold", pad=4, linespacing=1.15)
        ax.set_xlabel(r"$K=6$ ring schematic", fontsize=7.1, color="#444444", labelpad=3)
        ax.set_xticks([])
        ax.set_yticks([])

    ax = fig.add_subplot(outer[1])
    stages = ["after_conv1_mean", "after_pool1_mean", "after_conv2_mean", "after_pool2_mean", "after_gpool_mean"]
    x_lbls = ["Conv1", "Pool1", "Conv2", "Pool2", "GPool"]
    xs = np.arange(len(stages))

    series = [
        ("D4",  "151x151_s2_SP",          r"Arch $D_4$ · 151×151 (SP pad, $s=2$)",  C_FLAT,    "-o",  2.0),
        ("D16", "151x151_s2_SP",          r"Arch $D_{16}$ · 151×151 (SP pad, $s=2$)", "#E67E22", "--s", 1.5),
        ("D4",  "151x151_s1_parity_ctrl", r"Arch $D_4$ · 151×151 (stride-1 ctrl)",  C_S1,      "-.^", 1.7),
        ("D4",  "150x150_s2",             r"Arch $D_4$ · 150×150 (native, $s=2$)",   C_RAD,     "-D",  1.6),
        ("D16", "150x150_s2",             r"Arch $D_{16}$ · 150×150 (native, $s=2$)", "#145A32", ":v",  1.4),
    ]
    for grp, cfg, lbl, col, fmt, lw in series:
        sub = df_layers[(df_layers["group"] == grp) & (df_layers["config"] == cfg)]
        if len(sub) == 0:
            continue
        ys = np.maximum(sub[stages].values[0].astype(float), 1e-8)
        ax.plot(xs, ys, fmt, color=col, lw=lw, markersize=4.0, label=lbl)

    ax.annotate(
        r"$2.3\times 10^6\times$ jump",
        xy=(1.0, 0.249), xytext=(1.55, 0.014),
        fontsize=6.9, color=C_FLAT, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_FLAT, lw=0.8, connectionstyle="arc3,rad=-0.15"),
    )

    ax.set_yscale("log")
    ax.set_ylim(5e-8, 0.70)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_lbls)
    ax.set_ylabel(r"Relative exact $D_4$ error")
    ax.set_title(r"(c) Stage-wise exact $D_4$ error (shared weights)", fontsize=8.0, fontweight="bold", pad=4)
    ax.grid(True, which="major", axis="y", ls=":", alpha=0.55)
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.01, 0.42), fontsize=6.4, handlelength=2.0)

    fig.savefig(os.path.join(OUT_FIGS, "fig1_morphology_and_layer_audit.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_FIGS, "fig1_morphology_and_layer_audit.png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def _load_e2e_merged():
    df_e2e = pd.read_csv(os.path.join(FINAL_DIR, "final_2b_galaxy_predictions.csv"))
    p_orb = os.path.join(FINAL_DIR, "p1_2b_orbitperm_predictions.csv")
    if os.path.exists(p_orb):
        df_orb = pd.read_csv(p_orb)
        keep = [c for c in df_e2e.columns if c in df_orb.columns]
        df_e2e = pd.concat([df_e2e[keep], df_orb[keep]], ignore_index=True)
    return df_e2e


def _load_2c_merged():
    df_crx = pd.read_csv(os.path.join(FINAL_DIR, "final_2c_crossed_galaxy_predictions.csv"))
    p_2co = os.path.join(FINAL_DIR, "p1_2c_orbitperm_predictions.csv")
    if os.path.exists(p_2co):
        df_2co = pd.read_csv(p_2co)
        keep = [c for c in df_crx.columns if c in df_2co.columns]
        df_crx = pd.concat([df_crx[keep], df_2co[keep]], ignore_index=True)
    return df_crx


def make_fig2_pareto_and_frozen_controls(monochrome=False):
    df_e2e = _load_e2e_merged()
    df_crx = _load_2c_merged()
    df_m2b = pd.read_csv(os.path.join(FINAL_DIR, "p1_matched2b_frozen_predictions.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.25})

    if monochrome:
        cols = dict(van="#111111", flat="#333333", gap="#666666", g6="#555555", orb="#444444", rad="#000000")
        s_cols = ["#777777", "#111111", "#444444"]
    else:
        cols = dict(van=C_VAN, flat=C_FLAT, gap=C_GAP, g6=C_G6, orb=C_ORB, rad=C_RAD)
        s_cols = ["#7F8C8D", "#2C3E50", C_RAD]

    # Panel (a): End-to-End 5-fold CV Pareto (6 models including OrbitPerm!)
    meta_e2e = [
        ("Vanilla_Ctrl_O2_Blur", "Vanilla (Blur+O2)", cols["van"],  "X", (-38,   8)),
        ("D4_Flatten",           "D4 Flatten",        cols["flat"], "o", (-24, -24)),
        ("D4_GAP",               "D4 GAP (Table 4)",  cols["gap"],  "s", (  7,  -5)),
        ("D4_Global6Stat",       "D4 Global-6Stat",   cols["g6"],   "^", (  7,  -7)),
        ("D4_OrbitPerm_K6",      "D4 OrbitPerm",      cols["orb"],  "P", (  7,   4)),
        ("D4_Radial_K6",         "D4 Radial (K=6)",   cols["rad"],  "D", (-32,  10)),
    ]
    for m, lbl, col, mk, offset in meta_e2e:
        g = df_e2e[df_e2e["model"] == m]
        if len(g) == 0:
            continue
        acc = 100.0 * g["correct"].mean()
        d4f = 100.0 * g["d4_flipped"].mean()
        d16f = 100.0 * g["d16_flipped"].mean()
        ax1.scatter(d16f, acc, color=col, marker=mk, s=56, zorder=4, edgecolors="white", linewidths=0.6)
        tag = f"{lbl}\n($D_4$: {d4f:.1f}%)" if d4f > 0 else f"{lbl}\n($D_4$: 0.0%)"
        ax1.annotate(tag, (d16f, acc), xytext=offset, textcoords="offset points",
                     fontsize=6.5, color=col, fontweight="bold" if m == "D4_Radial_K6" else "normal",
                     linespacing=1.12)

    ax1.axvline(0, color="#BBBBBB", lw=0.7, ls=":")
    ax1.set_xlabel("32-view resampled PIL flip rate (%, lower is better)")
    ax1.set_ylabel("MiraBest Confident accuracy (%)")
    ax1.set_title(r"(a) End-to-end 5-fold CV ($N=833$ galaxies)", fontsize=8.3, fontweight="bold")
    ax1.set_xlim(-1.0, 24.8)
    ax1.set_ylim(78.2, 95.6)
    ax1.grid(True, ls=":", alpha=0.5)

    # Panel (b): Clean Dot-and-Error-Bar (Point-Range) Comparison across ALL FIVE heads!
    # Shows BOTH Matched-2B (~300 steps, Flatten trunk) AND 2C (~3,450 steps, Flatten & Radial trunks)!
    h_keys = [
        ("flatten",     "Flatten\n(2.50M)"),
        ("gap",         "GAP\n(12.4k)"),
        ("global6stat", "Global-6\n(22k)"),
        ("orbitperm",   "OrbPerm\n(22k)"),
        ("radial",      "Radial\n(22k)"),
    ]
    xs = np.arange(len(h_keys))
    series_cfg = [
        (df_m2b, "flatten_trained_trunk", "Matched2B_", "Matched-2B frozen (Flatten trunk, ~300 steps)", s_cols[0], "s", -0.22),
        (df_crx, "flatten_trained_trunk", "Frozen_",    "2C 8-view frozen (Flatten trunk, ~3.4k steps)", s_cols[1], "o",  0.00),
        (df_crx, "radial_trained_trunk",  "Frozen_",    "2C 8-view frozen (Radial trunk, ~3.4k steps)",  s_cols[2], "D",  0.22),
    ]

    for df_src, tsrc, prefix, lbl, col, mk, dx in series_cfg:
        vals, errs = [], []
        for h, _ in h_keys:
            g = df_src[(df_src["trunk_source"] == tsrc) & (df_src["model"] == f"{prefix}{h}")]
            fold_accs = g.groupby("fold")["correct"].mean().values * 100.0
            vals.append(100.0 * g["correct"].mean())
            errs.append(fold_accs.std(ddof=1) / np.sqrt(len(fold_accs)))
        ax2.errorbar(
            xs + dx, vals, yerr=errs, fmt=mk, color=col, markersize=5.2,
            capsize=2.4, lw=1.1, elinewidth=1.0, markeredgecolor="white", markeredgewidth=0.5,
            label=lbl, zorder=4
        )
        # Annotate key Radial & Flatten values cleanly
        if prefix == "Frozen_" and tsrc == "flatten_trained_trunk":
            for i, (h, _) in enumerate(h_keys):
                if h in ("flatten", "orbitperm", "radial"):
                    ax2.text(xs[i] + dx, vals[i] + errs[i] + 0.42, f"{vals[i]:.1f}",
                             ha="center", va="bottom", fontsize=6.4, color=col,
                             fontweight="bold" if h == "radial" else "normal")
        elif prefix == "Matched2B_":
            ax2.text(xs[4] + dx - 0.04, vals[4] - errs[4] - 0.55, f"{vals[4]:.1f}",
                     ha="center", va="top", fontsize=6.2, color=col)

    # Subtle vertical arrow highlighting the +3.6 pp jump from Matched-2B (88.0) -> 2C (91.6) on Radial!
    ax2.annotate(
        "+3.6 pp\n(budget)",
        xy=(4.0, 91.2), xytext=(3.18, 93.1),
        fontsize=6.2, color=s_cols[1], fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="->", color=s_cols[1], lw=0.75, connectionstyle="arc3,rad=-0.15"),
    )

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in h_keys], fontsize=7.0)
    ax2.set_ylabel("MiraBest Confident accuracy (%)")
    ax2.set_ylim(78.0, 96.2)
    ax2.set_title(r"(b) Frozen-trunk ablations ($N=833$, $\pm 1$ fold SE)", fontsize=8.3, fontweight="bold")
    ax2.grid(True, axis="y", ls=":", alpha=0.5)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
               loc="lower right", fontsize=6.0)

    if monochrome:
        fig.savefig(os.path.join(OUT_PROP, "fig_proposal_bw.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(OUT_PROP, "fig_proposal_bw.png"), bbox_inches="tight", dpi=220)
    else:
        fig.savefig(os.path.join(OUT_FIGS, "fig2_pareto_and_crossed_trunks.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(OUT_FIGS, "fig2_pareto_and_crossed_trunks.png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig3_convergence_and_uncertain():
    df_curv = pd.read_csv(os.path.join(FINAL_DIR, "final_2b_convergence_curves.csv"))
    p_co = os.path.join(FINAL_DIR, "p1_2b_orbitperm_curves.csv")
    if os.path.exists(p_co):
        df_curv = pd.concat([df_curv, pd.read_csv(p_co)], ignore_index=True)

    df_unc = pd.read_csv(os.path.join(FINAL_DIR, "final_uncertain_galaxy_predictions.csv"))
    p_uo = os.path.join(FINAL_DIR, "p1_uncertain_orbitperm_predictions.csv")
    if os.path.exists(p_uo):
        dfo = pd.read_csv(p_uo)
        keep = [c for c in df_unc.columns if c in dfo.columns]
        df_unc = pd.concat([df_unc[keep], dfo[keep]], ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw={"wspace": 0.25})

    styles = [
        ("Vanilla_Ctrl_O2_Blur", "Vanilla (Blur+O2)", C_VAN,  ":"),
        ("D4_Flatten",           "D4 Flatten",        C_FLAT, "-"),
        ("D4_GAP",               "D4 GAP",            C_GAP,  "--"),
        ("D4_Global6Stat",       "D4 Global-6Stat",   C_G6,   "-."),
        ("D4_OrbitPerm_K6",      "D4 OrbitPerm",      C_ORB,  (0, (3, 1, 1, 1))),
        ("D4_Radial_K6",         "D4 Radial (K=6)",   C_RAD,  "-"),
    ]
    for m, lbl, col, ls in styles:
        sub = df_curv[df_curv["model"] == m].groupby("epoch")["val_loss"].agg(["mean", "std"])
        if len(sub) == 0:
            continue
        eps = sub.index.values
        ax1.plot(eps, sub["mean"].values, ls=ls, color=col, lw=1.55, label=lbl)
        ax1.fill_between(eps, sub["mean"] - sub["std"] / np.sqrt(5), sub["mean"] + sub["std"] / np.sqrt(5),
                         color=col, alpha=0.11)
    ax1.set_xlabel(r"Epoch (equal $\mathrm{lr}=10^{-3}$, cosine schedule)")
    ax1.set_ylabel("Validation cross-entropy loss")
    ax1.set_title("(a) 5-fold validation loss trajectories", fontsize=8.3, fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(frameon=False, loc="upper right", fontsize=6.4, ncol=2, columnspacing=0.8)

    models = ["Vanilla_Ctrl_O2_Blur", "D4_Flatten", "D4_GAP", "D4_Global6Stat", "D4_OrbitPerm_K6", "D4_Radial_K6"]
    mlbls = ["Vanilla\nCtrl", "D4\nFlat", "D4\nGAP", "D4\nGlob6", "D4\nOrbP", "D4\nRad"]
    d4_vals, d16_vals = [], []
    for m in models:
        g = df_unc[df_unc["model"] == m]
        d4_vals.append(100.0 * g["d4_flipped"].mean())
        d16_vals.append(100.0 * g["d16_flipped"].mean())
    xs = np.arange(len(models))
    w = 0.37
    b1 = ax2.bar(xs - w / 2, d4_vals, width=w, color=C_FLAT, alpha=0.85, label=r"Exact $D_4$ flips (%)")
    b2 = ax2.bar(xs + w / 2, d16_vals, width=w, color=C_S1, alpha=0.85, label="32-view PIL flips (%)")
    for b, v in list(zip(b1, d4_vals)) + list(zip(b2, d16_vals)):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(mlbls, fontsize=7.0)
    ax2.set_ylabel("Galaxies flipping class over orbit (%)")
    ax2.set_ylim(0, max(d16_vals) + 8.5)
    ax2.set_title(r"(b) MiraBest Uncertain cohort ($N=389$)", fontsize=8.3, fontweight="bold")
    ax2.grid(True, axis="y", ls=":", alpha=0.5)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.6)

    fig.savefig(os.path.join(OUT_FIGS, "fig3_convergence_and_uncertain.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_FIGS, "fig3_convergence_and_uncertain.png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_FIGS, exist_ok=True)
    make_fig1_morphology_and_layer_audit()
    make_fig2_pareto_and_frozen_controls(monochrome=False)
    make_fig2_pareto_and_frozen_controls(monochrome=True)
    make_fig3_convergence_and_uncertain()
    print("All 4 vector figures (3 LNCS + 1 monochrome proposal) saved cleanly!")
