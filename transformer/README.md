# Distractors Slow Attention Even When the Path Is One Hop

Transformer study for COMP0090: keep the attention path at one hop and test
whether unused tokens still slow learning (Vaswani et al., 2017, §4).

## Files

| Path | Role |
|------|------|
| `run.py` | Train baseline / core / all studies |
| `check.py` | Recompute stats; write CSVs under `results/` |
| `attention.ipynb` | Notebook entry |
| `figures/` | Plots for the write-up |
| `results/contrasts.csv` | Paired length / distance / intervention contrasts |
| `results/gradients.csv` | First-step marker gradient diagnostics |
| `results/runs.csv` | Per-run learning times |
| `results/summary.json` | Machine-readable summary |
| `results/reference.json.gz` | Frozen reference for `check.py` |

## Quick check

```sh
python check.py
python check.py --extensions
make lab
```

Python 3.11+, PyTorch, NumPy, Pandas, SciPy, Matplotlib — see `requirements.txt`.
