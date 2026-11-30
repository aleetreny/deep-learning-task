"""
Compare a new per-galaxy prediction CSV with the committed (MPS-run) one. pandas only, no torch.

For every (model, trunk_source) present in both files it prints: N matched galaxies, accuracy and
D4 / 32-view (d16) flip counts in each run, the per-galaxy agreement rate of can_pred, and the mean
absolute difference of can_margin. Rows are matched on (model, trunk_source, fold, galaxy_id), so it
also works for the 2C and Uncertain CSVs.

Usage (from the repo root):
    python experiments/compare_runs.py results/full/final_2b_galaxy_predictions.csv
    python experiments/compare_runs.py results/full/final_uncertain_galaxy_predictions.csv \
        --ref experiments/final_option2/final_uncertain_galaxy_predictions.csv
"""
import os
import sys
import argparse

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = ["model", "trunk_source", "fold", "galaxy_id"]


def summarise(g):
    return pd.Series(dict(
        n=len(g), acc=100.0 * g["correct"].mean(),
        d4_flips=int(g["d4_flipped"].sum()), d16_flips=int(g["d16_flipped"].sum()),
    ))


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare a new prediction CSV with the committed reference.")
    p.add_argument("new_csv", help="CSV from your run, e.g. results/full/final_2b_galaxy_predictions.csv")
    p.add_argument("--ref", default=os.path.join(HERE, "final_option2", "final_2b_galaxy_predictions.csv"),
                   help="reference CSV (default: committed final_2b_galaxy_predictions.csv)")
    p.add_argument("--seed", type=int, default=None, help="only use rows of the new CSV with this seed (needs a seed column)")
    p.add_argument("--seed-offset", type=int, default=None,
                   help="only use rows with this seed_offset in BOTH CSVs (multiseed files, e.g. 1000)")
    p.add_argument("--out", default=None, help="optional path to save the comparison table as CSV")
    args = p.parse_args(argv)

    new = pd.read_csv(args.new_csv)
    ref = pd.read_csv(args.ref)
    if args.seed is not None:
        if "seed" not in new.columns:
            sys.exit("new CSV has no 'seed' column")
        new = new[new["seed"] == args.seed]
    if args.seed_offset is not None:
        if "seed_offset" not in new.columns or "seed_offset" not in ref.columns:
            sys.exit("--seed-offset needs a seed_offset column in both CSVs")
        new = new[new["seed_offset"] == args.seed_offset]
        ref = ref[ref["seed_offset"] == args.seed_offset]

    for name, df in (("new", new), ("ref", ref)):
        if df.duplicated(KEY).any():
            sys.exit(f"{name} CSV has duplicate {KEY} rows (several seeds in one file?); use --seed to pick one")

    m = new.merge(ref, on=KEY, suffixes=("_new", "_ref"), how="inner")
    if len(m) == 0:
        sys.exit("no overlapping (model, trunk_source, fold, galaxy_id) rows between the two CSVs")

    rows = []
    for (model, ts), g in m.groupby(["model", "trunk_source"], sort=False):
        rows.append(dict(
            model=model, trunk_source=ts, n=len(g),
            acc_new=100.0 * g["correct_new"].mean(), acc_ref=100.0 * g["correct_ref"].mean(),
            d4_flips_new=int(g["d4_flipped_new"].sum()), d4_flips_ref=int(g["d4_flipped_ref"].sum()),
            d16_flips_new=int(g["d16_flipped_new"].sum()), d16_flips_ref=int(g["d16_flipped_ref"].sum()),
            pred_agree_pct=100.0 * (g["can_pred_new"] == g["can_pred_ref"]).mean(),
            mean_abs_margin_diff=float((g["can_margin_new"] - g["can_margin_ref"]).abs().mean()),
        ))
    out = pd.DataFrame(rows)
    out["d_acc_pp"] = out["acc_new"] - out["acc_ref"]

    pd.set_option("display.width", 200)
    print(f"new: {args.new_csv}\nref: {args.ref}")
    print(f"matched rows: {len(m)} (new has {len(new)}, ref has {len(ref)})\n")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    only_new = sorted(set(map(tuple, new[["model", "trunk_source"]].drop_duplicates().values))
                      - set(map(tuple, ref[["model", "trunk_source"]].drop_duplicates().values)))
    if only_new:
        print(f"\nmodels only in the new CSV (not compared): {only_new}")
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
