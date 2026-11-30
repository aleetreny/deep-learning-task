# Member 3 handoff (branch `person_3`)

## What's on this branch
- `experiments/run_2b.py` does all of my part in one script. It trains the 6 models end to end on the 5 shared folds for seed offsets 0, 1000 and 2000 (seed = offset + 10*fold + 1, 60 epochs, lr 1e-3, same settings as the original 2B run). Each model is tested on its test fold and on the 389 Uncertain galaxies, and its checkpoint is saved. Output goes to `results/2b/`. If it stops, run it again and it skips the finished trainings. `--smoke` runs a quick 1 model, 1 fold, 2 epoch version into `results/smoke/`; `--device` picks cpu/cuda/mps (default auto, falls back to cpu).
- `experiments/audit_dataset.py` checks the data and folds: 833 Confident, 389 Uncertain, 1,222 unique images, no duplicates or overlap, FRI/FRII balance per fold and role, every galaxy in exactly one test fold, and folds/labels matching the committed CSVs. Use `--download` on the first run only.
- `experiments/splits.py` has the fold code (same sklearn calls and seeds as before) and the md5 helpers.
- `experiments/compare_runs.py` compares a new predictions CSV with the committed one.
- The existing scripts (`run_option2_final.py`, `run_p1_controls.py`, `run_p1_multiseed.py`) are unchanged. `run_2b.py` imports their models and training code.

## How to run (Windows, CPU)
Install Python 3.11 first, then from the repo root:
```powershell
py -3.11 -m venv C:\Users\benro\.venvs\mirabest
C:\Users\benro\.venvs\mirabest\Scripts\Activate.ps1
pip install -r requirements.txt
```
Keep numpy below 2 (e2cnn 0.2.3 needs it). If pip can't find the pinned torch, install the closest version from pytorch.org and write down which one. Keep the venv outside OneDrive.

Then, always from the repo root:
```powershell
python experiments/audit_all_tables.py            # sanity check on the committed CSVs
python experiments/audit_dataset.py --download    # every check should PASS (--download only the first time)
python experiments/run_2b.py --smoke              # quick test: 1 model, 1 fold, 2 epochs
python experiments/run_2b.py                      # full run, 6 models x 5 folds x 3 seeds = 90 trainings
```
The full run resumes if it stops, so if a night isn't enough just run it again the next night and it carries on. The CSVs are rewritten after every training, so a crash loses at most one. Time the smoke test first to estimate. The precomputed rotated views need about 4 GB of memory. If the download URL in `MiraBest.py` is dead, get `batches.tar.gz` from https://zenodo.org/records/4288837 and extract it so `data/mirabest/batches/data_batch_1` exists.

## For Member 4
- Use `results/2b/splits.csv` (columns `galaxy_id, md5, label, fold, role`, role is train/val/test). The existing scripts build the same folds, and `audit_dataset.py` checks this.
- Checkpoints are `results/2b/checkpoints/{model}_fold{k}_seed{s}.pt`, e.g. `D4_Flatten_fold0_seed1.pt`. With offset 0 the seeds are 1, 11, 21, 31, 41.
- Each file is a dict with `state_dict`, `model`, `fold`, `seed`, `seed_offset`, `epochs`, `lr`, `best_epoch`, `best_val_loss`, `train_ids`, `val_ids`, `test_ids` (Confident `galaxy_id`s).

```python
import sys; sys.path.insert(0, 'experiments')
from run_2b import loadCheckpoint
model, ckpt = loadCheckpoint('results/2b/checkpoints/D4_Flatten_fold0_seed1.pt', device='cpu')
feats = model.forward_trunk(x)   # x normalised with to_norm_tensor, gives (B, 16, 36, 36)
print(ckpt['fold'], ckpt['best_epoch'], len(ckpt['test_ids']))
```
The loaded model can be passed to `run_crossed_frozen_heads` in `run_option2_final.py`. If you load a state_dict by hand, call `model.eval()` before `load_state_dict`, because e2cnn only has its `filter` buffers in eval mode.

## For Member 5
All files are in `results/2b/`. Join across files on `md5`, because `galaxy_id` is 0-832 for Confident but a separate 0-388 for Uncertain.

| file | columns |
| :--- | :--- |
| `predictions_2b.csv` | same as `final_2b_galaxy_predictions.csv`, then `seed, md5, seed_offset` (833 x 6 models x 3 seeds rows) |
| `predictions_uncertain.csv` | same as `final_uncertain_galaxy_predictions.csv`, then `seed, md5, seed_offset` (389 per model, fold and seed) |
| `best_epochs.csv` | `fold, model, best_epoch, best_val_loss, seed, seed_offset` |
| `curves.csv` | `epoch, train_loss, val_loss, val_acc, fold, model, seed, seed_offset` |
| `splits.csv` | `galaxy_id, md5, label, fold, role` |

| column | meaning |
| :--- | :--- |
| `can_margin`, `can_prob`, `can_pred`, `correct` | logit(FRII) - logit(FRI) on the original image, P(FRII), 1 if margin > 0, 1 if right |
| `d4_m0..d4_m7`, `d4_logit_std`, `d4_flipped` | margins on the 8 exact D4 views, their std, 1 if the prediction changes in any view |
| `d16_logit_std`, `d16_flipped` | same for the 32 resampled views (16 rotations, with and without a flip) |
| `seed`, `seed_offset` | training seed, and which of the 3 repeats (0, 1000, 2000) |

OrbitPerm rows use the same evaluation as the other 5 models, so there are no `d16_m0..31` columns (`audit_all_tables.py` doesn't use them). `audit_all_tables.py` only reads the old file names in `experiments/final_option2`, so it needs a small change to read these files.

## Results will differ a bit
The committed CSVs were made on Apple MPS. CPU floating point is slightly different, so training follows a slightly different path even with the same seeds and folds. To check how far off it is:
```powershell
python experiments/compare_runs.py results/2b/predictions_2b.csv --seed-offset 0
python experiments/compare_runs.py results/2b/predictions_2b.csv --seed-offset 1000 --ref experiments/final_option2/p1_multiseed_predictions.csv
python experiments/compare_runs.py results/2b/predictions_uncertain.csv --seed-offset 0 --ref experiments/final_option2/final_uncertain_galaxy_predictions.csv experiments/final_option2/p1_uncertain_orbitperm_predictions.csv
```
It prints accuracy and flip counts for both runs, how often `can_pred` agrees and the mean margin difference. D4 flips for GAP, Global6Stat, OrbitPerm and Radial should be 0 in both, since those models are exactly D4 invariant.

## GPU
The laptop's GTX 1050 is on an old driver (461.40) and current torch builds probably won't run on it, so plan on CPU overnight or Colab (`--device cuda`). The default `--device auto` falls back to CPU by itself.
