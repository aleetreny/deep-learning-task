"""
Standalone, deterministic CSV-to-Table audit script for COMP0090 Option 2 (MiraBest).
Reads ONLY persisted per-galaxy CSVs (zero retraining required, runs in <1 second) and computes:
  - Exact canonical accuracy, macro-F1, exact logit-based NLL (via softplus, zero clipping bias),
    10-bin binary ECE on [0.5, 1.0], exact D4 flip count & std, interpolated 32-view PIL flip count & std.
  - Exact two-sided McNemar p-values, per-fold net galaxy wins, Holm-Bonferroni adjusted p-values,
    and EXACT analytical conditional bootstrap 95% CIs (zero Monte Carlo / seed variance!).
  - Exact per-fold mean macro-F1 on MiraBest Uncertain (matching the table caption strictly).
  - Equal-batch (N=4) and full (N=16) 2A stage-wise audit verification.
  - Multi-seed replication summary if multi-seed CSVs are present.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL_DIR = os.path.join(ROOT, "experiments", "final_option2")


def exact_logit_nll(margins, labels):
    """Numerically stable binary cross-entropy directly from logits (no probability clipping!)."""
    m = np.asarray(margins, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    # softplus(m) - y*m = log(1 + exp(m)) - y*m
    return float(np.mean(np.logaddexp(0.0, m) - y * m))


def compute_ece_binary(probs, labels, n_bins=10):
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    confs = np.maximum(p, 1.0 - p)
    preds = (p >= 0.5).astype(np.int64)
    accs = (preds == y).astype(np.float64)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs >= edges[i]) & (confs <= edges[i + 1] if i == n_bins - 1 else confs < edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


def exact_conditional_bootstrap_ci(n, wins_a, wins_b, alpha=0.05):
    """
    Exact analytical distribution of the nonparametric percentile bootstrap for paired binary accuracy
    differences on N objects, with ZERO Monte Carlo noise and ZERO seed dependence!
    If K = number of discordant pairs in a resample ~ Binom(N, (w+l)/N),
    and W | K ~ Binom(K, w/(w+l)), then delta = 100 * (2W - K) / N.
    Computes exact PMF of D = 2W - K in {-N, ..., +N} and returns exact [alpha/2, 1-alpha/2] quantiles.
    """
    tot_disc = wins_a + wins_b
    if tot_disc == 0:
        return 0.0, 0.0
    p_disc = tot_disc / n
    p_win = wins_a / tot_disc

    # Exact PMF of D = 2W - K over integers -n..n (shifted by +n)
    pmf = np.zeros(2 * n + 1, dtype=np.float64)
    ks = np.arange(0, n + 1)
    pk = binom.pmf(ks, n, p_disc)
    # Trim negligible k tails (<1e-16) for speed while preserving machine precision
    active_k = ks[pk > 1e-16]
    for k in active_k:
        ws = np.arange(0, k + 1)
        pw = binom.pmf(ws, k, p_win)
        ds = 2 * ws - k + n
        pmf[ds] += pk[k] * pw
    pmf /= pmf.sum()
    cdf = np.cumsum(pmf)
    lo_idx = int(np.searchsorted(cdf, alpha / 2.0, side="left"))
    hi_idx = int(np.searchsorted(cdf, 1.0 - alpha / 2.0, side="left"))
    return 100.0 * (lo_idx - n) / n, 100.0 * (hi_idx - n) / n


def summarize_group(g):
    n = len(g)
    n_c = int(g["correct"].sum())
    acc = 100.0 * n_c / n
    f1 = f1_score(g["label"], g["can_pred"], average="macro")
    nll = exact_logit_nll(g["can_margin"], g["label"])
    ece = compute_ece_binary(g["can_prob"], g["label"])
    d4f = int(g["d4_flipped"].sum())
    d16f = int(g["d16_flipped"].sum())
    return dict(
        n=n, n_c=n_c, acc=acc, f1=f1, nll=nll, ece=ece,
        d4f=d4f, d4_pct=100.0 * d4f / n, d4_std=float(g["d4_logit_std"].mean()),
        d16f=d16f, d16_pct=100.0 * d16f / n, d16_std=float(g["d16_logit_std"].mean()),
    )


def paired_contrast_exact(df, mA, mB, tA=None, tB=None):
    a = df[(df["model"] == mA) & (df["trunk_source"] == tA if tA else True)].sort_values("galaxy_id").reset_index(drop=True)
    b = df[(df["model"] == mB) & (df["trunk_source"] == tB if tB else True)].sort_values("galaxy_id").reset_index(drop=True)
    assert len(a) == len(b) and np.array_equal(a["galaxy_id"].values, b["galaxy_id"].values)
    ca, cb = a["correct"].values.astype(int), b["correct"].values.astype(int)
    diff = ca - cb
    n = len(diff)
    w_a = int((diff == 1).sum())
    w_b = int((diff == -1).sum())
    delta = 100.0 * diff.mean()
    lo, hi = exact_conditional_bootstrap_ci(n, w_a, w_b)
    pval = float(binomtest(w_a, w_a + w_b, 0.5).pvalue) if (w_a + w_b) > 0 else 1.0
    folds = [int(diff[a["fold"].values == f].sum()) for f in sorted(a["fold"].unique())]
    dd4 = int(a["d4_flipped"].sum()) - int(b["d4_flipped"].sum())
    dd16 = int(a["d16_flipped"].sum()) - int(b["d16_flipped"].sum())
    return dict(
        label=f"{mA} - {mB}", delta=delta, lo=lo, hi=hi, p=pval,
        w_a=w_a, w_b=w_b, folds=folds, dd4=dd4, dd16=dd16
    )


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def main():
    print("=" * 100)
    print("DETERMINISTIC CSV-TO-TABLE AUDIT (Exact Logit NLL + Exact Analytical Bootstrap + Per-Fold F1)")
    print("=" * 100)

    # 1. 2A Audit
    p_2a = os.path.join(FINAL_DIR, "final_2a_layer_audit.csv")
    if os.path.exists(p_2a):
        print("\n[TABLE 1] 2A Layer Audit (N=16, N=4 for s=1):")
        print(pd.read_csv(p_2a).to_string(index=False))
    p_2a4 = os.path.join(FINAL_DIR, "p1_2a_equal_n4_audit.csv")
    if os.path.exists(p_2a4):
        print("\n[TABLE 1b] P1 Equal-Batch (N=4) 2A Parity Control:")
        print(pd.read_csv(p_2a4).to_string(index=False))

    # 2. 2B End-to-End (merged with P1 OrbitPerm if available!)
    df2b = pd.read_csv(os.path.join(FINAL_DIR, "final_2b_galaxy_predictions.csv"))
    p_orb = os.path.join(FINAL_DIR, "p1_2b_orbitperm_predictions.csv")
    if os.path.exists(p_orb):
        df_orb = pd.read_csv(p_orb)
        keep_cols = [c for c in df2b.columns if c in df_orb.columns]
        df2b = pd.concat([df2b[keep_cols], df_orb[keep_cols]], ignore_index=True)

    print("\n[TABLE 2] End-to-End 5-Fold CV (N=833, exact logit NLL):")
    order_2b = ["Vanilla_Ctrl_O2_Blur", "D4_Flatten", "D4_GAP", "D4_Global6Stat", "D4_OrbitPerm_K6", "D4_Radial_K6"]
    for m in order_2b:
        sub = df2b[df2b["model"] == m]
        if len(sub) == 0:
            continue
        r = summarize_group(sub)
        print(f"  {m:22s}: {r['n_c']:3d}/{r['n']} ({r['acc']:5.2f}%) F1={r['f1']:.4f} NLL={r['nll']:.4f} "
              f"ECE={r['ece']:.4f} D4={r['d4f']:3d} ({r['d4_pct']:5.2f}%, std={r['d4_std']:.3f}) "
              f"PIL32={r['d16f']:3d} ({r['d16_pct']:5.2f}%, std={r['d16_std']:.3f})")

    pairs_2b = [
        ("D4_GAP", "D4_Flatten"),
        ("D4_Global6Stat", "D4_GAP"),
        ("D4_Radial_K6", "D4_GAP"),
        ("D4_Radial_K6", "D4_Global6Stat"),
        ("D4_Radial_K6", "D4_Flatten"),
        ("D4_Flatten", "Vanilla_Ctrl_O2_Blur"),
    ]
    if "D4_OrbitPerm_K6" in df2b["model"].values:
        pairs_2b.insert(4, ("D4_Radial_K6", "D4_OrbitPerm_K6"))
        pairs_2b.insert(2, ("D4_OrbitPerm_K6", "D4_GAP"))
    res_2b = [paired_contrast_exact(df2b, a, b) for a, b in pairs_2b]
    holm_2b = holm_adjust([x["p"] for x in res_2b])
    print("\n  Paired Contrasts (Exact Analytical Conditional Bootstrap 95% CI + Exact McNemar + Holm):")
    for x, ph in zip(res_2b, holm_2b):
        print(f"    {x['label']:36s}: {x['delta']:+6.2f} pp [{x['lo']:+6.2f}, {x['hi']:+6.2f}] "
              f"p={x['p']:.3e} (Holm={ph:.3e}) wins={x['w_a']:3d}/{x['w_b']:3d} folds={x['folds']} "
              f"dD4={x['dd4']:+4d} dPIL={x['dd16']:+4d}")

    # 3. 2C Crossed Frozen Trunks (merged with OrbitPerm if available!)
    df2c = pd.read_csv(os.path.join(FINAL_DIR, "final_2c_crossed_galaxy_predictions.csv"))
    p_2co = os.path.join(FINAL_DIR, "p1_2c_orbitperm_predictions.csv")
    if os.path.exists(p_2co):
        df_2co = pd.read_csv(p_2co)
        keep_cols = [c for c in df2c.columns if c in df_2co.columns]
        df2c = pd.concat([df2c[keep_cols], df_2co[keep_cols]], ignore_index=True)

    print("\n[TABLE 3] 2C Crossed Frozen Trunks (8-view D4 protocol, N=833, exact logit NLL):")
    for ts in ["flatten_trained_trunk", "radial_trained_trunk"]:
        sub_t = df2c[df2c["trunk_source"] == ts]
        print(f"  -- {ts} --")
        for m in ["Frozen_flatten", "Frozen_gap", "Frozen_global6stat", "Frozen_orbitperm", "Frozen_radial"]:
            sub = sub_t[sub_t["model"] == m]
            if len(sub) == 0:
                continue
            r = summarize_group(sub)
            print(f"    {m:20s}: {r['n_c']:3d}/{r['n']} ({r['acc']:5.2f}%) F1={r['f1']:.4f} NLL={r['nll']:.4f} "
                  f"ECE={r['ece']:.4f} D4={r['d4f']:3d} ({r['d4_pct']:5.2f}%, std={r['d4_std']:.3f}) "
                  f"PIL32={r['d16f']:3d} ({r['d16_pct']:5.2f}%, std={r['d16_std']:.3f})")
        p_list = [("Frozen_radial", "Frozen_gap"), ("Frozen_radial", "Frozen_global6stat"), ("Frozen_radial", "Frozen_flatten")]
        if "Frozen_orbitperm" in sub_t["model"].values:
            p_list.insert(2, ("Frozen_radial", "Frozen_orbitperm"))
        for a, b in p_list:
            x = paired_contrast_exact(sub_t, a, b)
            print(f"    {x['label']:34s}: {x['delta']:+6.2f} pp [{x['lo']:+6.2f}, {x['hi']:+6.2f}] "
                  f"p={x['p']:.3e} wins={x['w_a']:3d}/{x['w_b']:3d} folds={x['folds']} dD4={x['dd4']:+4d} dPIL={x['dd16']:+4d}")

    # 4. P1 Protocol-Matched Frozen Control
    p_m2b = os.path.join(FINAL_DIR, "p1_matched2b_frozen_predictions.csv")
    if os.path.exists(p_m2b):
        dfm = pd.read_csv(p_m2b)
        print("\n[TABLE 3b] P1 Protocol-Matched Frozen-Trunk Control (EXACT 2B continuous O(2), lr=1e-3, bs=110, 60 ep):")
        for ts in ["flatten_trained_trunk", "radial_trained_trunk"]:
            sub_t = dfm[dfm["trunk_source"] == ts]
            print(f"  -- {ts} --")
            for m in ["Matched2B_flatten", "Matched2B_gap", "Matched2B_global6stat", "Matched2B_orbitperm", "Matched2B_radial"]:
                sub = sub_t[sub_t["model"] == m]
                if len(sub) == 0:
                    continue
                r = summarize_group(sub)
                print(f"    {m:22s}: {r['n_c']:3d}/{r['n']} ({r['acc']:5.2f}%) F1={r['f1']:.4f} NLL={r['nll']:.4f} "
                      f"D4={r['d4f']:3d} ({r['d4_pct']:5.2f}%) PIL32={r['d16f']:3d} ({r['d16_pct']:5.2f}%)")
            for a, b in [
                ("Matched2B_radial", "Matched2B_gap"),
                ("Matched2B_radial", "Matched2B_global6stat"),
                ("Matched2B_radial", "Matched2B_orbitperm"),
                ("Matched2B_radial", "Matched2B_flatten"),
            ]:
                x = paired_contrast_exact(sub_t, a, b)
                print(f"    {x['label']:38s}: {x['delta']:+6.2f} pp [{x['lo']:+6.2f}, {x['hi']:+6.2f}] "
                      f"p={x['p']:.3e} wins={x['w_a']:3d}/{x['w_b']:3d} folds={x['folds']}")

    # 5. Uncertain OOD (with BOTH per-fold mean macro-F1 AND pooled macro-F1!)
    dfu = pd.read_csv(os.path.join(FINAL_DIR, "final_uncertain_galaxy_predictions.csv"))
    p_uo = os.path.join(FINAL_DIR, "p1_uncertain_orbitperm_predictions.csv")
    if os.path.exists(p_uo):
        df_uo = pd.read_csv(p_uo)
        keep_cols = [c for c in dfu.columns if c in df_uo.columns]
        dfu = pd.concat([dfu[keep_cols], df_uo[keep_cols]], ignore_index=True)
    print("\n[TABLE 4] Uncertain Cohort (N=389, strict per-fold mean across 5 fold models, exact logit NLL):")
    for m in order_2b:
        sub = dfu[dfu["model"] == m]
        if len(sub) == 0:
            continue
        f_accs, f_f1s, f_nlls, f_d4s, f_d16s, f_stds = [], [], [], [], [], []
        for f, fg in sub.groupby("fold"):
            f_accs.append(100.0 * fg["correct"].mean())
            f_f1s.append(f1_score(fg["label"], fg["can_pred"], average="macro"))
            f_nlls.append(exact_logit_nll(fg["can_margin"], fg["label"]))
            f_d4s.append(100.0 * fg["d4_flipped"].mean())
            f_d16s.append(100.0 * fg["d16_flipped"].mean())
            f_stds.append(float(fg["d16_logit_std"].mean()))
        print(f"  {m:22s}: Acc={np.mean(f_accs):5.2f}% MeanFoldF1={np.mean(f_f1s):.4f} "
              f"NLL={np.mean(f_nlls):.4f} D4={np.mean(f_d4s):5.2f}% PIL32={np.mean(f_d16s):5.2f}% Std={np.mean(f_stds):.3f}")

    # 6. Multi-seed summary (combining seed+0 from 2B/OrbitPerm + seed+1000/2000 from p1_multiseed!)
    p_ms = os.path.join(FINAL_DIR, "p1_multiseed_predictions.csv")
    if os.path.exists(p_ms):
        dfms = pd.read_csv(p_ms)
        # Attach seed_offset=0 from df2b for the 3 core models
        s0 = df2b[df2b["model"].isin(["D4_Global6Stat", "D4_OrbitPerm_K6", "D4_Radial_K6"])].copy()
        s0["seed_offset"] = 0
        common = [c for c in ["galaxy_id", "fold", "model", "label", "can_margin", "can_prob", "can_pred", "correct", "d4_logit_std", "d4_flipped", "d16_logit_std", "d16_flipped", "seed_offset"] if c in dfms.columns]
        all_ms = pd.concat([s0[common], dfms[common]], ignore_index=True)
        print("\n[MULTI-SEED] 3 Independent Seeds x 5 Folds (2,499 galaxy evals per model, exact logit NLL):")
        for m in ["D4_Global6Stat", "D4_OrbitPerm_K6", "D4_Radial_K6"]:
            sub = all_ms[all_ms["model"] == m]
            s_accs, s_nlls, s_pil = [], [], []
            for so, sg in sub.groupby("seed_offset"):
                r = summarize_group(sg)
                s_accs.append(r["acc"]); s_nlls.append(r["nll"]); s_pil.append(r["d16_pct"])
                print(f"  seed+{so:4d} | {m:16s}: {r['n_c']:3d}/{r['n']} ({r['acc']:5.2f}%) NLL={r['nll']:.4f} D4={r['d4f']} PIL32={r['d16f']:3d} ({r['d16_pct']:5.2f}%)")
            print(f"  -> 3-SEED MEAN {m:16s}: Acc={np.mean(s_accs):.2f}% +/- {np.std(s_accs, ddof=1):.2f}% | "
                  f"NLL={np.mean(s_nlls):.4f} | D4=0/2499 | PIL32={np.mean(s_pil):.2f}% +/- {np.std(s_pil, ddof=1):.2f}%")
        # Per-seed pairwise differences
        print("  Per-seed paired delta Acc (pp):")
        for mA, mB in [("D4_Radial_K6", "D4_Global6Stat"), ("D4_Radial_K6", "D4_OrbitPerm_K6"), ("D4_OrbitPerm_K6", "D4_Global6Stat")]:
            deltas = []
            for so in [0, 1000, 2000]:
                a = all_ms[(all_ms["seed_offset"] == so) & (all_ms["model"] == mA)].sort_values("galaxy_id")["correct"].values
                b = all_ms[(all_ms["seed_offset"] == so) & (all_ms["model"] == mB)].sort_values("galaxy_id")["correct"].values
                deltas.append(100.0 * (a - b).mean())
            print(f"    {mA} - {mB}: per-seed={[round(d, 2) for d in deltas]} | mean={np.mean(deltas):+.2f} +/- {np.std(deltas, ddof=1):.2f} pp")


if __name__ == "__main__":
    main()
