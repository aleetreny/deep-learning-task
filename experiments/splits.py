"""
Shared cross-validation split and image-hash helpers.

ONE place that builds the outer 5-fold split and the inner train/val split used by
run_option2_final.py, run_p1_controls.py, run_p1_multiseed.py and audit_dataset.py, so the
scripts cannot drift apart. The parameters and the order of sklearn calls are exactly those of
the original inline code:

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr_val_idx, te_idx) in enumerate(skf.split(all_imgs, all_lbls)):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=100 + fold)
        sub_tr, sub_va = next(sss.split(all_imgs[tr_val_idx], all_lbls[tr_val_idx]))
        tr_idx = tr_val_idx[sub_tr]; va_idx = tr_val_idx[sub_va]

Both splitters use an integer random_state, so they never touch numpy/torch global RNG state.
sklearn only uses X for its length, but callers can pass the image array to keep calls literal.

Only needs numpy, pandas and scikit-learn (no torch).
"""
import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

N_FOLDS = 5
OUTER_SEED = 42
VAL_SIZE = 0.18
INNER_SEED_BASE = 100

SPLIT_COLUMNS = ["galaxy_id", "md5", "label", "fold", "role"]


def make_splits(labels, X=None):
    """
    Returns a list of (fold, tr_idx, va_idx, te_idx) for the 5 outer folds, where the index
    arrays index into the 833-galaxy Confident array (= galaxy_id).
    """
    labels = np.asarray(labels)
    if X is None:
        X = np.zeros((len(labels), 1), dtype=np.float32)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=OUTER_SEED)
    out = []
    for fold, (tr_val_idx, te_idx) in enumerate(skf.split(X, labels)):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=INNER_SEED_BASE + fold)
        sub_tr, sub_va = next(sss.split(X[tr_val_idx], labels[tr_val_idx]))
        out.append((fold, tr_val_idx[sub_tr], tr_val_idx[sub_va], te_idx))
    return out


def image_md5(im):
    """MD5 of the raw uint8 150x150 array (C order), identical to the duplicate check in run_option2_final.py."""
    return hashlib.md5(im.tobytes()).hexdigest()


def image_md5s(imgs):
    return [image_md5(im) for im in imgs]


def splits_frame(splits, labels, md5s):
    """One row per galaxy per fold: galaxy_id, md5, label, fold, role (train/val/test)."""
    labels = np.asarray(labels)
    rows = []
    for fold, tr_idx, va_idx, te_idx in splits:
        role = np.empty(len(labels), dtype=object)
        role[tr_idx] = "train"
        role[va_idx] = "val"
        role[te_idx] = "test"
        for gid in range(len(labels)):
            rows.append(dict(galaxy_id=gid, md5=md5s[gid], label=int(labels[gid]), fold=int(fold), role=role[gid]))
    return pd.DataFrame(rows, columns=SPLIT_COLUMNS)


def write_splits_csv(path, splits, labels, md5s):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df = splits_frame(splits, labels, md5s)
    df.to_csv(path, index=False)
    return df


def append_seed_md5(records, seed, md5_by_id):
    """Appends `seed` and `md5` (looked up by galaxy_id) as the LAST two keys of each per-galaxy record."""
    for r in records:
        r["seed"] = int(seed)
        r["md5"] = md5_by_id[int(r["galaxy_id"])]
    return records
