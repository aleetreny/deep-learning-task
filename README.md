# Path Length and the Difficulty of Learning Long-Range Dependencies

Code and saved results for our UCL COMP0090 study of Vaswani et al. (2017, §4): whether shorter paths make long-range dependencies easier to learn.

We use a synthetic recall task. The model must recover a marked digit from a sequence in `{0, …, 7}`. We vary marker distance `d` and sequence length `n` separately.

- **Transformer.** One block, two heads, width 24, no positional encoding. The marker stays one attention step from the query. Adding distractors still slows learning, especially under SGD.
- **LSTM.** Standard vs chrono forget-gate initialisation (Tallec & Ollivier, 2018). At long distance, chrono initialisation is what lets the model reach the learning criterion within budget.

All examples are generated from fixed seeds on CPU. No external dataset is downloaded.

**Authors:** Turkan Badalzade, Rivan Chanian, Alejandro Treny Ortega, Paul Privat de Fressenel, Ben Rock.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick verification (no training)

Rebuild reported statistics from the saved runs:

```sh
cd option_attention_path
python verify_all.py
```

Print LSTM numbers from the saved summary:

```sh
python lstm_experiment.py
```

Check the compact Transformer package:

```sh
cd ../transformer
python check.py
```

## Full reproduction

Training is deterministic given the seed. Use `--jobs` for parallel CPU runs.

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

Compact Transformer retrain (optional):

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

## Repository layout

```
option_attention_path/   Main study (Transformer + LSTM + theory + stats)
  final_experiment.py    Tuning, evaluation, fixed-rate runs, interventions
  final_theory.py        Toy SGD/Adam model and float64 checks
  verify_all.py          Rebuilds reported numbers from saved runs
  plot_final.py          Figures from saved results
  attention_stats.py     Paired bootstrap and statistics figures
  lstm_experiment.py     Standalone LSTM (standard vs chrono)
  experiment.py          Shared models, sampler, training loop
  results/final/         Per-run JSON files and summary.json
transformer/             Compact Transformer package
  run.py, check.py, attention.ipynb, figures/, results/
claim_section/           Claim and literature notes
report/                  Group report PDF
requirements.txt
```

## Acknowledgements

- Path-length discussion: Vaswani et al., *Attention Is All You Need* (2017).
- Chrono LSTM gates: Tallec & Ollivier (2018).
- Models and training use PyTorch.

Saved run files under `option_attention_path/results/final/` are included so verification works offline. There are no trained weight checkpoints.
