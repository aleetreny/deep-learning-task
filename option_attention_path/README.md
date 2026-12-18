# Attention path-length study

Main experiment package for the COMP0090 group project: synthetic marked-digit recall while varying marker distance `d` and sequence length `n`. Covers the Transformer (one hop, distractors) and LSTM (standard vs chrono), plus theory checks and verification from saved runs.

The compact Transformer package and LNCS figures live in [`../transformer/`](../transformer/). The submitted group report is [`../report/Path_Length_and_Long_Range_Dependencies.pdf`](../report/Path_Length_and_Long_Range_Dependencies.pdf). Root setup notes are in [`../README.md`](../README.md).

## Files

| Path | Role |
| --- | --- |
| `final_experiment.py` | Tuning, evaluation, fixed-rate runs, interventions |
| `final_theory.py` | Toy SGD/Adam model and float64 checks |
| `verify_all.py` | Rebuilds reported numbers from `results/final/` |
| `plot_final.py` | Study figures under `results/final/fig*` |
| `attention_stats.py` | Paired bootstrap stats and `results/fig_*.pdf` |
| `lstm_experiment.py` | Standalone LSTM (standard vs chrono) |
| `experiment.py` | Shared models, sampler, training loop |
| `extensions.py` | Extra grids (position, length/distance) |
| `EXECUTIVE_SUMMARY.md` / `REPORT_FINAL.md` | Verified numerical notes |
| `docs/proposal.pdf` | Earlier proposal write-up |
| `results/final/` | Per-run JSON, `summary.json`, `theory.json` |

Pilot scripts (`analyze.py`, `sensitivity.py`, `verify_gradients.py`) and older figures under `results/` are kept for audit; the submission numbers come from `results/final/`.

## Quick checks (no training)

From this directory, with the root `requirements.txt` environment:

```sh
cd option_attention_path
python verify_all.py
python plot_final.py
python attention_stats.py
python lstm_experiment.py
```

`attention_stats.py` resolves paths from its own location and reads first-step gradients from `../transformer/results/gradients.csv`.
