# Member 3 handoff (branch `person_3`)

Member 3 owns the training side: the 5-fold CV of all models (2B), the extra seeds, the dataset/split checks and the Uncertain-set evaluation. This note covers what changed on this branch, the file formats Members 4 and 5 need, and how to run everything on a Windows laptop.

## What changed

| File | Change |
| :--- | :--- |
| `experiments/splits.py` (new) | One helper, `make_splits(labels)`, builds the outer 5-fold split and the inner train/val split. It uses the same parameters and call order as the old inline code (`StratifiedKFold(5, shuffle=True, random_state=42)`, then `StratifiedShuffleSplit(test_size=0.18, random_state=100+fold)`). All three training scripts now call it. It also holds the MD5 helper and the `splits.csv` writer. |
| `experiments/audit_dataset.py` (new) | Dataset and split audit, with no training. Writes `results/splits.csv`, `results/image_hashes.csv` and `results/dataset_audit.json`. Exits with status 1 if any check fails. |
| `experiments/compare_runs.py` (new) | Compares a new prediction CSV with the committed one (pandas only). |
| `experiments/run_option2_final.py` | Adds CLI options, `--device` with CPU fallback, checkpoint saving, `splits.csv`, and appends `seed` and `md5` columns. |
| `experiments/run_p1_multiseed.py` | Same additions. Adds `--seed-offsets` (default `1000 2000`). |
| `experiments/run_p1_controls.py` | Same additions, for the OrbitPerm, Flatten and Radial models it trains end to end. |
| `.gitignore` | Ignores `checkpoints/` folders and `results/smoke/`. |

All defaults reproduce the original runs: same seeds, same folds, same epochs, same output names, and the same columns in the same order. The only difference is two new columns at the end of each row. I checked that `make_splits` reproduces the fold of every galaxy in the committed `final_2b_galaxy_predictions.csv` (833/833 match, scikit-learn 1.7.2).

**Warning:** the default `--out-dir` is still `experiments/final_option2`, which overwrites the committed CSVs. Always pass `--out-dir results/...` for new runs.

## New options

`run_option2_final.py`:
- `--out-dir`, `--data-dir` (default `data/mirabest`)
- `--folds 0 1 ...` (default all), `--epochs` (default 60)
- `--models` (any of `Vanilla_Ctrl_O2_Blur D4_Flatten D4_GAP D4_Global6Stat D4_Radial_K6`)
- `--seed-offset` (default 0; seed = offset + fold*10 + 1)
- `--device auto|cpu|cuda|mps` (`auto` tries cuda, then mps, then cpu)
- `--skip-2a`, `--skip-2c`, `--skip-uncertain`, `--skip-d16`
- `--save-checkpoints` (the default) or `--no-save-checkpoints`

`run_p1_multiseed.py` takes the same options except the skips, plus `--seed-offsets`. `run_p1_controls.py` takes `--folds`, `--epochs`, `--device`, `--skip-2a`, `--out-dir`, `--data-dir` and the checkpoint flags.

## File formats

### `splits.csv` (written by `audit_dataset.py` and by every training run)

There is one row per Confident galaxy per fold (833 × 5 = 4,165 rows):

| column | meaning |
| :--- | :--- |
| `galaxy_id` | Row index into the Confident array, built as the 729 train-batch images followed by the 104 test-batch images (0–832). |
| `md5` | MD5 of the raw uint8 150×150 image. |
| `label` | 0 = FRI, 1 = FRII. |
| `fold` | 0–4. |
| `role` | `train`, `val` or `test` for that fold. |

Each fold has 546 train galaxies, 120 or 121 validation galaxies and 166 or 167 test galaxies. Every galaxy is in exactly one test fold.

### Checkpoints (for Member 4)

Checkpoints are saved to `<out-dir>/checkpoints/{model}_fold{k}_seed{s}.pt`, for example `D4_Flatten_fold0_seed1.pt`. Seed `s` is `offset + 10*k + 1`, so with the default offset the seeds are 1, 11, 21, 31 and 41. Each file is a plain dict:

- `state_dict`: weights taken in eval mode at the best-validation-loss epoch.
- `model`, `fold`, `seed`, `best_epoch`, `best_val_loss`.
- `config`: `arch`, `arch_module` and `constructor_kwargs` (used to rebuild the model), plus `head_type`, `image_size`, `pad_to_151`, `lr`, `epochs`, `weight_decay`, `batch_size`, `optimizer`, `scheduler`, `augmentation`, `selection` and `normalisation` (`(x/255 - 0.0031) / 0.0350`).
- `train_ids`, `val_ids`, `test_ids`: Confident `galaxy_id`s for that fold.
- `git_commit`, `torch_version`, `e2cnn_version`.

Multiseed checkpoints also contain `seed_offset`. The D16 bonus model is saved as `D16_global6stat_origsplit_fold0_seed42.pt`, with `*_batch_ids` that index the original train and test batches.

To reload a trained trunk for the frozen-trunk experiments, run this from the repo root:

```python
import sys; sys.path.insert(0, "experiments")
from run_option2_final import load_checkpoint, set_device

dev = set_device("cpu")
model, ck = load_checkpoint("results/full/checkpoints/D4_Flatten_fold0_seed1.pt", device=dev)
feats = model.forward_trunk(x_norm.to(dev))   # (B, 16, 36, 36) trunk features after group pooling
```

`run_crossed_frozen_heads(model, "flatten_trained_trunk", fold, ...)` in `run_option2_final.py` accepts this model directly.

To reload by hand, rebuild the model with `DNSteerableLeNetFinal(**ck["config"]["constructor_kwargs"])`, call `.eval()`, and only then call `load_state_dict(ck["state_dict"])`. The order matters because e2cnn's `R2Conv` only has its `filter` buffer in eval mode. If you want the trunk weights without the head, use `strict=False` and drop the `fc*` keys, which is what the existing frozen-trunk code does.

### Prediction CSVs (for Member 5)

`final_2b_galaxy_predictions.csv`, `final_2c_crossed_galaxy_predictions.csv`, `final_uncertain_galaxy_predictions.csv` and `final_2d_d16_global6stat_predictions.csv` have these columns:

`galaxy_id, fold, model, trunk_source, label, can_margin, can_prob, can_pred, correct, d4_logit_std, d4_flipped, d16_logit_std, d16_flipped, d4_m0..d4_m7, seed, md5`

- `can_margin` is logit(FRII) − logit(FRI) on the unrotated image. `can_prob` is P(FRII). `can_pred` is 1 if the margin is above 0.
- `d4_*` columns cover the 8 exact D4 views. `d4_m0..7` are the margins and `d4_flipped` is 1 if the prediction changes in any view.
- `d16_*` columns cover the 32 PIL-rotated views (16 rotations, each with and without a flip).
- `seed` is the seed of the trained model. In 2C and Matched-2B rows it is the seed of the trunk. The 2C head itself is initialised with `seed + 77`.
- `md5` is the image hash.
- `galaxy_id` means different things in different files:
  - Confident files: 0–832.
  - Uncertain file: 0–388, a separate numbering. Each galaxy appears 5 times, once per fold model.
  - D16 file: 0–103, the index within the original test batch.
  - Use `md5` to join across files.

The `p1_*` files from `run_p1_controls.py` and `run_p1_multiseed.py` have the same leading columns, then `d16_m0..d16_m31` (except the Uncertain OrbitPerm file). The multiseed file then has `seed_offset, best_epoch`. Every file ends with `seed, md5`.

## Windows setup (CPU)

The laptop is a Surface Book 2. Its GTX 1050 (2 GB) runs an old driver (461.40), and a current torch release is unlikely to support that GPU and driver. Plan on CPU (run overnight) or Google Colab. `--device auto` falls back to CPU by itself if CUDA is missing or broken.

Install Python 3.11 first: the repo targets 3.11 and the laptop currently only has 3.10. Then run:

```powershell
py -3.11 -m venv C:\Users\benro\.venvs\mirabest
C:\Users\benro\.venvs\mirabest\Scripts\Activate.ps1
cd "<path to>\deep-learning-task"
pip install -r requirements.txt
```

The torch wheels on PyPI for Windows are CPU-only, so this installs CPU torch. If pip cannot find `torch==2.15.0` / `torchvision==0.29.2`, install the nearest available pair from https://pytorch.org/get-started/locally/ and note the versions you used. Keep `numpy` below 2, because `e2cnn 0.2.3` needs that. Keep the venv outside OneDrive so OneDrive does not sync thousands of files.

### Data

Run `python experiments/audit_dataset.py --download` once. It downloads into `data/mirabest/` using the URL in `MiraBest.py` (jb.man.ac.uk). If that URL is dead, download `batches.tar.gz` from Zenodo (https://zenodo.org/records/4288837) and extract it so that `data/mirabest/batches/data_batch_1` exists. I have not checked that the Zenodo archive passes the MD5 checks in `MiraBest.py`. Always run the scripts from the repo root, because `data/mirabest` is a relative path.

## Run order

```powershell
# (a) sanity check: recompute the paper tables from the committed CSVs (seconds; needs only numpy/pandas/scipy/sklearn)
python experiments/audit_all_tables.py

# (b) dataset + split audit -> results/splits.csv, results/dataset_audit.json (must print all PASS)
python experiments/audit_dataset.py

# (c) smoke test: 1 fold, 2 epochs, no 2C / D16 (a few minutes on CPU)
python experiments/run_option2_final.py --folds 0 --epochs 2 --skip-2c --skip-d16 --out-dir results/smoke --device cpu

# (d) full 2B: 5 models x 5 folds x 60 epochs + Uncertain. 2A belongs to Member 2, 2C to Member 4, D16 to Member 2.
python experiments/run_option2_final.py --out-dir results/full --skip-2a --skip-2c --skip-d16 --device cpu
#     The 6th model (D4_OrbitPerm_K6) is trained by run_p1_controls.py. That script also runs 2C-OrbitPerm and
#     the Matched-2B frozen control, so agree with Member 4 who runs it:
#     python experiments/run_p1_controls.py --out-dir results/full --skip-2a --device cpu

# (e) extra seeds: Global6Stat, OrbitPerm, Radial at seed offsets 1000 and 2000
python experiments/run_p1_multiseed.py --out-dir results/multiseed --device cpu
#     For the other 3 models at the same seeds (one out-dir per offset):
python experiments/run_option2_final.py --out-dir results/seed1000 --seed-offset 1000 --models Vanilla_Ctrl_O2_Blur D4_Flatten D4_GAP --skip-2a --skip-2c --skip-d16 --device cpu
```

A long run can be split across nights with `--folds`, for example `--folds 0 1`, then `--folds 2 3 4` into a different out-dir. The CSVs are rewritten after every fold, so a crash loses at most one fold.

The original runs took about 43 minutes (2B with everything) and 35 minutes (multiseed) on Apple MPS. I have not timed a CPU run. Expect several hours, and time the smoke test first to estimate.

## Comparing with the committed results

New numbers will differ slightly from the committed CSVs. Those were produced on Apple MPS, and CPU floating point and kernels differ, so training follows a slightly different path even with identical seeds and splits. `audit_dataset.py` confirms the splits are the same. To see how far the predictions differ:

```powershell
python experiments/compare_runs.py results/full/final_2b_galaxy_predictions.csv
python experiments/compare_runs.py results/full/final_uncertain_galaxy_predictions.csv --ref experiments/final_option2/final_uncertain_galaxy_predictions.csv
python experiments/compare_runs.py results/multiseed/p1_multiseed_predictions.csv --ref experiments/final_option2/p1_multiseed_predictions.csv --seed-offset 1000
```

For each model it prints accuracy and D4 / 32-view flip counts for both runs, the percentage of galaxies with the same `can_pred`, and the mean absolute margin difference. The D4 flip counts for GAP, Global6Stat, OrbitPerm and Radial should be exactly 0 in both runs, because those models are D4-invariant by construction. Accuracy and 32-view flips will vary a little.

`audit_all_tables.py` only reads `experiments/final_option2/`. To build the paper tables from a new run, copy that run's CSVs into a scratch copy of that folder, or point Member 5 at the `results/` CSVs.
