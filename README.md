# Path Length and the Difficulty of Learning Long-Range Dependencies

COMP0090 group code for the report *Path Length and the Difficulty of Learning Long-Range Dependencies*.

**Authors:** Turkan Badalzade, Rivan Chanian, Alejandro Treny Ortega, Paul Privat de Fressenel, Ben Rock (UCL).

This ZIP/repo contains the experiment code, pinned dependencies, saved results needed to rebuild the reported statistics, and reproduction steps. The PDF report stands alone: markers do not need to run the code to grade the evidence.

No external dataset is required. Every training example is generated from a fixed seed on CPU.

## What to submit on Moodle

1. **PDF report** — `report/Path_Length_and_Long_Range_Dependencies.pdf` (or your final Overleaf export).
2. **This code tree as a ZIP** — include this README, `requirements.txt`, code, experiment settings, and the saved `results/` used for verification. Do **not** pack virtualenvs, `__pycache__`, or large checkpoints (there are none).

## Layout

```
option_attention_path/   Main group study (Transformer + LSTM + theory + stats)
  final_experiment.py    Tuning, evaluation, fixed-rate runs, interventions
  final_theory.py        Toy SGD/Adam model and float64 checks
  verify_all.py          Rebuilds reported numbers from saved runs
  plot_final.py          Report figures from saved results
  attention_stats.py     Paired bootstrap / Member 5 statistics figures
  lstm_experiment.py     Standalone LSTM (standard vs chrono)
  experiment.py          Shared models, sampler, training loop
  results/final/         Per-run JSON + summary.json (verification source)
  results/lstm_standalone/
transformer/             Compact Transformer package (Rivan Chanian)
  run.py, check.py, attention.ipynb, figures/, results/
claim_section/           Claim / literature draft materials (Alejandro)
report/                  Group report PDF
requirements.txt         Pinned Python dependencies
```

## Branch / member sources (GitHub)

Merged from `aleetreny/deep-learning-task`:

| Source branch | Contribution |
| --- | --- |
| `attention-experiment` | Shared attention/LSTM experiment code, saved runs, stats figures |
| `rivan-transformer` | Compact Transformer runner / checker (`transformer/`) |
| `claim-section` | Claim-section LaTeX notes (`claim_section/`) |
| `LSTM-experiment` / `member5-stats` | Overlap with `attention-experiment` (LSTM script + stats already included there) |

Galaxy / MiraBest branches (`main`, `person_3`) are **not** part of this report and are excluded.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick verification (no training)

Rebuild every summary statistic from the saved runs and check against `results/final/summary.json`:

```sh
cd option_attention_path
python verify_all.py
```

Print LSTM table numbers from the saved summary:

```sh
python lstm_experiment.py
```

Compact Transformer check (Rivan package):

```sh
cd ../transformer
python check.py
```

## Full reproduction (optional)

Deterministic given seeds. Use `--jobs` for parallel CPU runs.

```sh
cd option_attention_path
python final_experiment.py tune --jobs 8
python final_experiment.py test --jobs 8
python final_experiment.py fixed --jobs 8
python final_experiment.py reverse --jobs 8
python final_experiment.py mechanisms --jobs 8
python final_theory.py
python verify_all.py --write
python plot_final.py
python attention_stats.py
```

Standalone LSTM cross-check:

```sh
python lstm_experiment.py --train
```

Compact Transformer (optional retrain):

```sh
cd ../transformer
python run.py core --jobs 4
python check.py
```

## Experiment settings

| Setting | Value |
| --- | --- |
| Task | Recall marked digit in `{0,…,7}`; chance 12.5% |
| Length / distance | `n ∈ {32, 128}`, `d ∈ {4, 24}` |
| Embedding / LSTM hidden | 24 / 22 |
| Attention | 1 block, 2 heads, no positional encoding |
| Batch / validation | 32 per update / 512 held-out |
| Budget / criterion | 1000 updates; 2× consecutive val ≥ 90% (every 25 steps) |
| Fixed rates | Adam 0.01, SGD 0.4 |
| Seeds | tune 4101–4103; eval 4201–4210 |

## Acknowledgements / reused code

- Experiment design follows Vaswani et al. (2017) path-length discussion; chrono LSTM gates follow Tallec & Ollivier (2018).
- PyTorch is used for models and training.
- Group code evolved in `aleetreny/deep-learning-task`; this tree is the Moodle-oriented merge of the path-length branches only.

## Large files

Saved run JSONs under `option_attention_path/results/final/` are included so `verify_all.py` works offline. There are no trained weight checkpoints and no downloaded datasets.
