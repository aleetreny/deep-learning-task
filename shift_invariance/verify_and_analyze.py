"""Independent re-evaluation + statistics. Run after run_all.py has finished.

1. Re-evaluates every checkpoint with a SEPARATE shift implementation (torch.roll / explicit
   zero-fill loop) and checks acc_none, acc_rand and consistency against the JSON written at
   train time (tolerance 0.15 pp, MPS kernels are not bit-deterministic).
2. Checks the exactness predictions from the saved shift grids:
   - every circular BlurPool/MaxPool model: logits unchanged (rel. dev < 1e-5) for shifts in (16Z)^2;
   - every circular APS model: logits unchanged for all 1024 shifts.
3. Paired statistics vs the MaxPool baseline (same seed, same setting): per-seed differences,
   mean, 95% t-interval (n=3), and McNemar exact test on pooled per-image clean predictions.
4. Writes summary.csv, paired.csv, checks.txt.
"""
import glob
import json
import math
import os
import sys

import numpy as np
import torch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import VGG13, device, load_cifar  # noqa: E402

RES = os.path.join(HERE, "results")
dev = device()
xtr, ytr, xte, yte = load_cifar(dev)
del xtr, ytr
yc = yte.cpu()
checks, fails = [], 0


def check(name, cond, info=""):
    global fails
    fails += 0 if cond else 1
    checks.append(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


def roll_shift(x, a, b, pad):
    """Independent shift: per-sample loop. circular -> torch.roll; zeros -> explicit slicing."""
    out = torch.empty_like(x)
    for i in range(len(x)):
        ai, bi = int(a[i]), int(b[i])
        if pad == "circular":
            out[i] = torch.roll(x[i], (ai, bi), (1, 2))
        else:
            o = torch.zeros_like(x[i]); H, W = x.shape[2:]
            hs, he = max(ai, 0), H + min(ai, 0); ws, we = max(bi, 0), W + min(bi, 0)
            o[:, hs:he, ws:we] = x[i, :, hs - ai:he - ai, ws - bi:we - bi]
            out[i] = o
    return out


sys.path.insert(0, HERE)
import run_all_spec  # noqa: E402  (list of expected runs, no side effects)
expected = {f"{k}-{f}_{p}_aug{a}_s{s}" for f, k, p, a, s in run_all_spec.RUNS}
found = {os.path.basename(j)[:-5] for j in glob.glob(os.path.join(RES, "*.json"))}
check("all expected runs present", expected <= found, f"missing: {sorted(expected - found)}")
for j in glob.glob(os.path.join(RES, "*.json")):
    r0 = json.load(open(j))
    ok = (r0["epochs"] == run_all_spec.EPOCHS and r0["lr"] == 0.05 and r0["bs"] == 128 and r0["grid_n"] == 1000
          and os.path.exists(j[:-5] + ".pt") and os.path.exists(j[:-5] + ".npz"))
    check(f"config+artifacts {r0['tag']}", ok)

rows, clean_preds = [], {}
for jf in sorted(glob.glob(os.path.join(RES, "*.json"))):
    r = json.load(open(jf))
    m = VGG13(r["filt"], r["kind"], r["pad"]).to(dev).eval()
    m.load_state_dict(torch.load(jf[:-5] + ".pt", map_location=dev))
    lo, hi = r["grid_offsets"]

    @torch.no_grad()
    def predict(x):
        return torch.cat([m(x[i:i + 1000]).argmax(1).cpu() for i in range(0, len(x), 1000)])

    p_clean = predict(xte)
    clean_preds[r["tag"]] = p_clean.numpy()
    acc = (p_clean == yc).float().mean().item()
    g = torch.Generator().manual_seed(1234)   # same draw order as train.py
    agree, accr = [], []
    for _ in range(5):
        a = (torch.randint(lo, hi, (10000,), generator=g), torch.randint(lo, hi, (10000,), generator=g))
        b = (torch.randint(lo, hi, (10000,), generator=g), torch.randint(lo, hi, (10000,), generator=g))
        pa = predict(roll_shift(xte, *a, r["pad"])); pb = predict(roll_shift(xte, *b, r["pad"]))
        agree.append((pa == pb).float().mean().item()); accr.append((pa == yc).float().mean().item())
    cons, accr = float(np.mean(agree)), float(np.mean(accr))
    for k, v in [("acc_none", acc), ("consistency", cons), ("acc_rand", accr)]:
        check(f"re-eval {r['tag']} {k}", abs(v - r[k]) < 0.0015, f"json {r[k]:.4f} vs re-eval {v:.4f}")

    z = np.load(jf[:-5] + ".npz")
    md, offs = z["maxdev"], list(z["offsets"])
    rel = md / r["logit_scale"]
    if r["pad"] == "circular":
        lat = [(i, j) for i, a in enumerate(offs) for j, b in enumerate(offs) if a % 16 == 0 and b % 16 == 0]
        check(f"exact periodic-16 {r['tag']}", max(rel[i, j] for i, j in lat) < 1e-5,
              f"max rel dev on (16Z)^2 = {max(rel[i, j] for i, j in lat):.1e}")
        if r["kind"] == "aps":
            check(f"exact all-shift APS {r['tag']}", rel.max() < 1e-5, f"max rel dev over 1024 shifts = {rel.max():.1e}")
        else:
            off = [rel[i, j] for i, a in enumerate(offs) for j, b in enumerate(offs) if a % 16 or b % 16]
            check(f"not invariant off-lattice {r['tag']}", min(off) > 1e-3, f"min rel dev off (16Z)^2 = {min(off):.1e}")
    # extra grid metrics (reviewer): exact all-pairs agreement over the grid, small-shift agreement
    # (|dy|,|dx| <= 3, Chaman's CIFAR range), worst SHARED-shift accuracy, 4-direction 1-px flips
    pred = z["pred"]; lab = z["labels"]; n_img = pred.shape[2]
    def pair_agree(P):          # P: [S, n] predictions -> exact independent-pair agreement
        cnt = np.stack([(P == c).sum(0) for c in range(10)])   # [10, n]
        return float(((cnt / P.shape[0]) ** 2).sum(0).mean())
    r["grid_pair_agreement"] = pair_agree(pred.reshape(-1, n_img))
    small = [(i, j) for i, a in enumerate(offs) for j, b in enumerate(offs)
             if min(a % 32, -a % 32) <= 3 and min(b % 32, -b % 32) <= 3]
    r["grid_pair_agreement_le3px"] = pair_agree(np.stack([pred[i, j] for i, j in small]))
    r["grid_worst_shared_shift_acc"] = float((pred == lab[None, None]).mean(2).min())
    i0 = offs.index(0)
    nb = [((i0 + di) % len(offs), (i0 + dj) % len(offs)) for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]]
    r["flip_rate_1px_4dir"] = float(np.mean([(pred[i, j] != pred[i0, i0]).mean() for i, j in nb]))
    if r["kind"] == "aps" and r["pad"] == "circular":
        r["aps_raw_disagreements_grid"] = int((pred != pred[i0, i0][None, None]).sum())
    rows.append(dict(r, acc_none_re=acc, consistency_re=cons, acc_rand_re=accr))

# ------------------------------------------------------------------ summary
keys = ["acc_none", "acc_rand", "consistency", "grid_pair_agreement", "grid_pair_agreement_le3px",
        "grid_frac_invariant_images", "grid_worst_case_acc", "grid_worst_shared_shift_acc",
        "grid_mean_acc", "flip_rate_1px_4dir"]
groups = {}
for r in rows:
    groups.setdefault((r["pad"], r["aug"], r["kind"], r["filt"]), []).append(r)
order = {"delta1": 0, "rect2": 1, "tri3": 2, "bin5": 3}
with open(os.path.join(RES, "summary.csv"), "w") as f:
    f.write("pad,aug,method,n_seeds," + ",".join(f"{k}_mean,{k}_sd" for k in keys) + "\n")
    for (pad, aug, kind, filt), rs in sorted(groups.items(), key=lambda t: (t[0][0], t[0][1], t[0][2] == "aps", order[t[0][3]])):
        vals = [f"{np.mean([r[k] for r in rs]):.4f},{np.std([r[k] for r in rs], ddof=1) if len(rs) > 1 else 0:.4f}" for k in keys]
        f.write(f"{pad},{aug},{kind}-{filt},{len(rs)}," + ",".join(vals) + "\n")

# ------------------------------------------------------------------ paired vs baseline
with open(os.path.join(RES, "paired.csv"), "w") as f:
    f.write("pad,aug,method,metric,diff_mean_pp,ci95_lo,ci95_hi,per_seed_diffs,mcnemar_b,mcnemar_c,mcnemar_p\n")
    for (pad, aug, kind, filt), rs in groups.items():
        if (kind, filt) == ("blur", "delta1"):
            continue
        base = {r["seed"]: r for r in groups.get((pad, aug, "blur", "delta1"), [])}
        pairs = [(r, base[r["seed"]]) for r in rs if r["seed"] in base]
        if not pairs:
            continue
        for k in ["acc_none", "acc_rand", "consistency", "grid_worst_case_acc"]:
            d = np.array([100 * (r[k] - b[k]) for r, b in pairs])
            if len(d) > 1:
                h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
            else:
                h = float("nan")
            bb = cc = 0; pv = float("nan")
            if k == "acc_none":
                for r, b in pairs:
                    cr = clean_preds[r["tag"]] == yc.numpy(); cb = clean_preds[b["tag"]] == yc.numpy()
                    bb += int((cr & ~cb).sum()); cc += int((~cr & cb).sum())
                pv = stats.binomtest(bb, bb + cc, 0.5).pvalue if bb + cc else 1.0
            f.write(f"{pad},{aug},{kind}-{filt},{k},{d.mean():.2f},{d.mean()-h:.2f},{d.mean()+h:.2f},"
                    f"{' '.join(f'{x:.2f}' for x in d)},{bb},{cc},{pv:.3g}\n")

with open(os.path.join(RES, "checks.txt"), "w") as f:
    f.write("\n".join(checks) + f"\n\n{len(checks) - fails}/{len(checks)} checks passed\n")
print("\n".join(checks[-5:]))
print(f"{len(checks) - fails}/{len(checks)} checks passed; runs: {len(rows)}")
