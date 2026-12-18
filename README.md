# Path Length and the Difficulty of Learning Long-Range Dependencies

Code and results for our UCL COMP0090 (Introduction to Deep Learning) group report.

Vaswani et al. (2017, §4) give shorter paths between positions as one reason self-attention may learn long-range dependencies more easily than recurrent networks. We test this claim on a synthetic recall task. The model must recall a marked digit from a sequence of random digits in {0, …, 7}. We vary two things separately: the distance `d` between the marker and the query, and the sequence length `n`, which sets how many distractors there are.

- **Transformer.** One block, two heads, width 24, no positional encoding. The marker is always one attention step from the query. Adding 96 distractors (n = 32 → 128) still slowed learning: by 311 updates with SGD and 45 with Adam after tuning.

- **LSTM.** We compare standard and chrono initialisation (Tallec & Ollivier, 2018) of the forget-gate bias. At d = 24 the standard LSTM never reached the criterion within 1,000 updates, but the chrono LSTM always did.

Everything runs on CPU. No dataset is downloaded: every example is generated from a fixed seed.

## Setup

We used Python 3.13 with the versions pinned in `requirements.txt`.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quick check, no training (a few seconds)

```sh
cd option_attention_path
python verify_all.py
```

`verify_all.py` reads the saved per-run results in `results/final/` and rebuilds every summary statistic from them. This covers the event times, the paired differences and the 95% bootstrap intervals (20,000 resamples of the paired seed differences). It stops with an error if any number disagrees with `results/final/summary.json` or with the numbers in the Markdown reports. If everything matches, it prints three `OK` lines.

To print the LSTM results (Table 4) and the forget-gate decay `f^d` (Section 4.2) from the saved results:

```sh
python lstm_experiment.py
```

## Where each result in the report comes from

All paths are relative to `option_attention_path/`. Each run is saved as one JSON file holding its configuration, its validation curve and its event time.

| Report item | Produced by | Saved in |
| --- | --- | --- |
| Table 1 (settings) | constants at the top of `final_experiment.py` and `experiment.py` | — |
| Learning-rate selection (tuning seeds 4101–4103) | `final_experiment.py tune` | `results/final/tune/`, `results/final/selected_rates.json` |
| Tuned runs (evaluation seeds 4201–4210), Table 4, Table 3 "Distractors (tuned)", Fig. 1b | `final_experiment.py test` | `results/final/test/` |
| Fixed-rate runs, Table 3 rows 1, 2, 4 and "Distractors (fixed)", Fig. 1a, Fig. 1d (Boost, Scale) | `final_experiment.py fixed` | `results/final/fixed/` |
| Fig. 1d (Shrink) | `final_experiment.py reverse` | `results/final/reverse/` |
| Table 3 "Chrono vs. standard" (same rate), Fig. 1d (Forward, Q/K) | `final_experiment.py mechanisms` | `results/final/mechanisms/` |
| Table 2 (single-margin SGD/Adam simulation), Fig. 1c (first-update ratios), float64 checks of Eqs. (3)–(4) | `final_theory.py` | `results/final/theory.json` |
| Paired differences and 95% intervals | `verify_all.py` | `results/final/summary.json` |
| Working figures | `plot_final.py` | `results/final/fig*.{pdf,png}` |
| Statistics section. Computes the paired differences, bootstrap intervals and its figures (learning survival, contrasts, single-margin model, first-step gradient ratios) | `attention_stats.py` | `fig_learning.pdf`, `fig_contrasts.pdf`, `fig_scalar.pdf`, `fig_gradients.pdf` |

## Full reproduction

Training is deterministic given the seed: the model initialisation, the training batches and the 512 validation examples each use their own fixed generator. On one CPU core, a 1,000-update run takes from a few seconds to about 25 seconds, depending on `n` and the model. `--jobs` sets how many runs go in parallel.

```sh
cd option_attention_path
# 1. Choose learning rates on the tuning seeds, then train on the evaluation seeds.
python final_experiment.py tune --jobs 8         # writes selected_rates.json
python final_experiment.py test --jobs 8         # uses the selected rates
# 2. Fixed-rate runs and interventions.
python final_experiment.py fixed --jobs 8
python final_experiment.py reverse --jobs 8
python final_experiment.py mechanisms --jobs 8
#    (or all five phases in order: python final_experiment.py all --jobs 8)
# 3. Analytical checks and the toy optimiser model.
python final_theory.py
# 4. Statistics and figures.
python verify_all.py --write    # rebuilds summary.json and the number blocks in the Markdown reports
python plot_final.py
```

`python verify_all.py --replay` also retrains three runs from scratch and compares them with the saved files.

### Standalone LSTM script

`lstm_experiment.py` holds the LSTM experiment in a single file, so the chrono initialisation can be read on its own. It sets `U ~ U[1, 24]`, the forget-gate bias to `log U` and the input-gate bias to `-log U`, with `T_max = 25`. With `--train` it reruns a smaller grid with both initialisations, both optimisers, all four `(n, d)` cells and three seeds, at the fixed rates (Adam 0.01, SGD 0.4). It writes the result to `results/lstm_standalone/runs.csv`. The numbers in the report come from `final_experiment.py`; this script is a cross-check.

```sh
python lstm_experiment.py --train                    # seeds 4201–4203
python lstm_experiment.py --train --seeds 4201 4202  # choose seeds
```

## Experiment settings

| Setting | Value |
| --- | --- |
| Sequence length, marker distance | n ∈ {32, 128}, d ∈ {4, 24} |
| Embedding width / LSTM hidden size | 24 / 22 |
| Attention heads / feed-forward width | 2 / 32 |
| Batch / validation set | 32 freshly sampled examples per update / 512 held-out examples |
| Loss, gradient clipping | cross-entropy, global norm 1 |
| Fixed rates | Adam 0.01, SGD 0.4 |
| Candidate rates | Adam {0.003, 0.01, 0.03, 0.06}, SGD {0.1, 0.4, 1.2, 2.4} |
| Seeds | tuning 4101–4103, evaluation 4201–4210 |
| Learning criterion | second consecutive validation check (every 25 updates) at ≥ 90% accuracy; runs that never reach it count as 1,000 updates |

Learning rates are chosen on the tuning seeds only, and the evaluation seeds are never used for selection. A rate is chosen to minimise the mean capped updates, with ties broken by final validation loss and then by the smaller rate.

## Repository layout

```
option_attention_path/
  final_experiment.py   main study: tuning, evaluation, fixed-rate runs, interventions
  final_theory.py       float64 checks of the derivations and the single-margin SGD/Adam model
  verify_all.py         rebuilds every reported number from the raw runs and checks it
  plot_final.py         figures from the saved results
  attention_stats.py    Computes steps-to-threshold, paired bootstrap and the report's figures
  lstm_experiment.py    standalone LSTM (standard vs. chrono) script
  extensions.py         extra fixed-rate checks (positional encodings, deeper and wider models)
  experiment.py         shared models, data sampler and training loop
  sensitivity.py, analyze.py, verify_gradients.py, design.json
                        earlier pilot study; its results are in results/ outside results/final/
  REPORT_FINAL.md, EXECUTIVE_SUMMARY.md
                        longer working notes, with all result tables
  docs/proposal.{tex,pdf}
                        project proposal
  results/final/        per-run JSON files, logs, summary.json, theory.json, figures
  results/sources/      citation-count snapshots used for the reception section
shift_invariance/       earlier, unrelated pilot on BlurPool shift invariance (CIFAR-10)
```

`shift_invariance/` is kept for completeness and is not used in the report. It needs CIFAR-10, which `common.py` expects as `data/cifar10/{train,test}.npz`, converted from the `uoft-cs/cifar10` dataset on Hugging Face. Model weights and per-image shift grids are not committed.

## Acknowledgements

The models, data generator and training loop are our own, written with PyTorch. Chrono initialisation follows Tallec & Ollivier, *Can recurrent neural networks warp time?* (ICLR 2018). The path-length claim we test is from Vaswani et al., *Attention Is All You Need* (NeurIPS 2017).
