"""
MiraBest dataset + split audit (Member 3). No training, no GPU, runs in well under a minute.

Checks, using the same loader classes and image/label construction as run_option2_final.py:
  - counts per subset (Confident / Uncertain), per original batch (train / test) and per class (FRI=0 / FRII=1)
  - image shape and dtype
  - MD5 of every raw uint8 150x150 array, duplicates inside each subset and overlap between subsets
  - whether the totals match the proposal: 833 Confident, 389 Uncertain, 1,222 unique MD5 hashes
  - the exact outer 5-fold split and inner train/val split (shared helper experiments/splits.py),
    per-fold FRI/FRII counts per role, every galaxy in exactly one test fold
  - (if present) that the committed 2B / Uncertain prediction CSVs use the same fold assignment and labels

Writes <out-dir>/splits.csv, <out-dir>/image_hashes.csv and <out-dir>/dataset_audit.json.
Exits with status 1 if any check fails.

Usage (from the repo root):
    python experiments/audit_dataset.py
    python experiments/audit_dataset.py --download        # fetch MiraBest first if data/mirabest is empty
"""
import os
import sys
import json
import argparse
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from MiraBest import MBFRConfident, MBFRUncertain
from splits import make_splits, image_md5s, write_splits_csv, N_FOLDS, OUTER_SEED, VAL_SIZE, INNER_SEED_BASE

EXPECTED = dict(n_confident=833, n_uncertain=389, n_unique_md5=1222)
COMMITTED_DIR = os.path.join(HERE, "final_option2")
CLASS_NAMES = {0: "FRI", 1: "FRII"}


def load_subsets(data_dir, download=False):
    """
    Replicates the loading block at the top of main() in run_option2_final.py exactly (that script has
    no standalone loader function to import): train batches first, then the test batch, channel 0,
    labels as int64. galaxy_id is the row index of the concatenated array.
    """
    tr_ds = MBFRConfident(data_dir, train=True, download=download)
    te_ds = MBFRConfident(data_dir, train=False, download=download)
    un_tr = MBFRUncertain(data_dir, train=True, download=download)
    un_te = MBFRUncertain(data_dir, train=False, download=download)

    tr_imgs, tr_lbls = tr_ds.data[:, :, :, 0], np.array(tr_ds.targets, dtype=np.int64)
    te_imgs, te_lbls = te_ds.data[:, :, :, 0], np.array(te_ds.targets, dtype=np.int64)
    all_imgs = np.concatenate([tr_imgs, te_imgs], axis=0)
    all_lbls = np.concatenate([tr_lbls, te_lbls], axis=0)
    unc_imgs = np.concatenate([un_tr.data[:, :, :, 0], un_te.data[:, :, :, 0]], axis=0)
    unc_lbls = np.concatenate([np.array(un_tr.targets, dtype=np.int64), np.array(un_te.targets, dtype=np.int64)], axis=0)
    return dict(
        confident=dict(imgs=all_imgs, lbls=all_lbls, n_train_batch=len(tr_imgs), n_test_batch=len(te_imgs)),
        uncertain=dict(imgs=unc_imgs, lbls=unc_lbls, n_train_batch=len(un_tr.data), n_test_batch=len(un_te.data)),
    )


def class_counts(lbls):
    c = Counter(int(v) for v in lbls)
    return {CLASS_NAMES.get(k, str(k)): int(c.get(k, 0)) for k in sorted(set(c) | {0, 1})}


def duplicate_groups(md5s):
    by_hash = {}
    for gid, h in enumerate(md5s):
        by_hash.setdefault(h, []).append(gid)
    return [ids for ids in by_hash.values() if len(ids) > 1]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--data-dir", default="data/mirabest", help="MiraBest root (default: data/mirabest, relative to cwd)")
    p.add_argument("--out-dir", default="results", help="where to write splits.csv / dataset_audit.json (default: results)")
    p.add_argument("--download", action="store_true", help="download MiraBest into --data-dir if missing")
    p.add_argument("--reference-dir", default=COMMITTED_DIR,
                   help="directory with committed prediction CSVs to cross-check folds/labels (default: experiments/final_option2)")
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    checks = {}
    report = dict(data_dir=os.path.abspath(args.data_dir), expected=EXPECTED)

    subsets = load_subsets(args.data_dir, download=args.download)
    md5 = {}
    for name, s in subsets.items():
        imgs, lbls = s["imgs"], s["lbls"]
        md5[name] = image_md5s(imgs)
        n_tr = s["n_train_batch"]
        dups = duplicate_groups(md5[name])
        report[name] = dict(
            n=int(len(imgs)),
            n_train_batch=int(n_tr), n_test_batch=int(s["n_test_batch"]),
            class_counts=class_counts(lbls),
            class_counts_train_batch=class_counts(lbls[:n_tr]),
            class_counts_test_batch=class_counts(lbls[n_tr:]),
            image_shape=list(imgs.shape[1:]), dtype=str(imgs.dtype),
            pixel_min=int(imgs.min()), pixel_max=int(imgs.max()),
            n_unique_md5=len(set(md5[name])),
            duplicate_groups=dups,
        )
        checks[f"{name}_no_duplicates"] = len(dups) == 0
        checks[f"{name}_shape_150x150"] = tuple(imgs.shape[1:]) == (150, 150)
        checks[f"{name}_dtype_uint8"] = imgs.dtype == np.uint8
        checks[f"{name}_labels_binary"] = set(np.unique(lbls).tolist()) <= {0, 1}

    overlap = sorted(set(md5["confident"]) & set(md5["uncertain"]))
    overlap_pairs = [dict(md5=h, confident_ids=[i for i, x in enumerate(md5["confident"]) if x == h],
                          uncertain_ids=[i for i, x in enumerate(md5["uncertain"]) if x == h]) for h in overlap]
    n_unique_total = len(set(md5["confident"]) | set(md5["uncertain"]))
    report["overlap_confident_uncertain"] = overlap_pairs
    report["n_unique_md5_total"] = n_unique_total
    checks["no_confident_uncertain_overlap"] = len(overlap) == 0
    checks["n_confident_is_833"] = report["confident"]["n"] == EXPECTED["n_confident"]
    checks["n_uncertain_is_389"] = report["uncertain"]["n"] == EXPECTED["n_uncertain"]
    checks["n_unique_md5_is_1222"] = n_unique_total == EXPECTED["n_unique_md5"]

    # image_hashes.csv: one row per image in both subsets
    rows = []
    for name, s in subsets.items():
        for gid, h in enumerate(md5[name]):
            rows.append(dict(subset=name, galaxy_id=gid, orig_batch="train" if gid < s["n_train_batch"] else "test",
                             label=int(s["lbls"][gid]), md5=h))
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "image_hashes.csv"), index=False)

    # Splits (Confident only, exactly as in run_option2_final.py)
    conf = subsets["confident"]
    lbls = conf["lbls"]
    n = len(lbls)
    splits = make_splits(lbls, X=conf["imgs"])
    df_split = write_splits_csv(os.path.join(args.out_dir, "splits.csv"), splits, lbls, md5["confident"])
    test_count = np.zeros(n, dtype=np.int64)
    fold_rows = []
    disjoint_ok, cover_ok = True, True
    for fold, tr_idx, va_idx, te_idx in splits:
        test_count[te_idx] += 1
        s_tr, s_va, s_te = set(tr_idx.tolist()), set(va_idx.tolist()), set(te_idx.tolist())
        disjoint_ok &= not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)
        cover_ok &= len(s_tr | s_va | s_te) == n
        row = dict(fold=int(fold))
        for role, idx in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]:
            cc = class_counts(lbls[idx])
            row[f"{role}_n"] = int(len(idx))
            row[f"{role}_FRI"] = cc["FRI"]
            row[f"{role}_FRII"] = cc["FRII"]
        fold_rows.append(row)
    checks["each_galaxy_in_exactly_one_test_fold"] = bool((test_count == 1).all())
    checks["train_val_test_disjoint_per_fold"] = bool(disjoint_ok)
    checks["train_val_test_cover_all_per_fold"] = bool(cover_ok)
    checks["splits_csv_rows"] = len(df_split) == N_FOLDS * n
    report["split_params"] = dict(outer="StratifiedKFold", n_splits=N_FOLDS, shuffle=True, outer_random_state=OUTER_SEED,
                                  inner="StratifiedShuffleSplit", val_size=VAL_SIZE,
                                  inner_random_state=f"{INNER_SEED_BASE} + fold")
    report["per_fold_counts"] = fold_rows

    # Cross-check against committed prediction CSVs (fold assignment + labels), if present
    p2b = os.path.join(args.reference_dir, "final_2b_galaxy_predictions.csv")
    if os.path.exists(p2b):
        ref = pd.read_csv(p2b, usecols=["galaxy_id", "fold", "label"]).drop_duplicates()
        fold_of = np.full(n, -1, dtype=np.int64)
        for fold, _, _, te_idx in splits:
            fold_of[te_idx] = fold
        ok = (ref["galaxy_id"].nunique() == len(ref) == n
              and bool((fold_of[ref["galaxy_id"].values] == ref["fold"].values).all())
              and bool((lbls[ref["galaxy_id"].values] == ref["label"].values).all()))
        checks["matches_committed_2b_folds_and_labels"] = bool(ok)
    pun = os.path.join(args.reference_dir, "final_uncertain_galaxy_predictions.csv")
    if os.path.exists(pun):
        ref_u = pd.read_csv(pun, usecols=["galaxy_id", "label"]).drop_duplicates()
        u_lbls = subsets["uncertain"]["lbls"]
        ok_u = (ref_u["galaxy_id"].nunique() == len(ref_u) == len(u_lbls)
                and bool((u_lbls[ref_u["galaxy_id"].values] == ref_u["label"].values).all()))
        checks["matches_committed_uncertain_labels"] = bool(ok_u)

    report["checks"] = {k: bool(v) for k, v in checks.items()}
    report["all_passed"] = all(checks.values())
    with open(os.path.join(args.out_dir, "dataset_audit.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Readable summary
    print("=" * 78)
    print("MiraBest dataset audit")
    print("=" * 78)
    for name in ("confident", "uncertain"):
        r = report[name]
        print(f"{name:10s}: n={r['n']} (train batch {r['n_train_batch']}, test batch {r['n_test_batch']}) "
              f"classes={r['class_counts']} shape={r['image_shape']} dtype={r['dtype']} "
              f"unique_md5={r['n_unique_md5']} duplicate_groups={len(r['duplicate_groups'])}")
    print(f"overlap Confident/Uncertain: {len(overlap)} images; unique MD5 total: {n_unique_total}")
    print("\nPer-fold counts (n / FRI / FRII):")
    for r in fold_rows:
        print(f"  fold {r['fold']}: train {r['train_n']}/{r['train_FRI']}/{r['train_FRII']}  "
              f"val {r['val_n']}/{r['val_FRI']}/{r['val_FRII']}  test {r['test_n']}/{r['test_FRI']}/{r['test_FRII']}")
    print("\nChecks:")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\nWrote {os.path.join(args.out_dir, 'splits.csv')}, image_hashes.csv, dataset_audit.json")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
