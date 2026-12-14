# A short path is not a strong path

Transformer half of the COMP0090 group study of Vaswani et al. (2017) §4: keep the attention path at one hop and test whether distractors still slow learning.

**Team note:** [`report.pdf`](report.pdf) (source [`report.tex`](report.tex)).  
**Longer proposal:** [`docs/proposal.pdf`](docs/proposal.pdf).

## Layout

| Path | Role |
|------|------|
| `run.py` | Train baseline / core / all studies |
| `check.py` | Recompute stats; write CSVs under `results/` |
| `attention.ipynb` | Notebook entry |
| `figures/` | Plots for the team note |
| `results/contrasts.csv` | Paired length / distance / intervention contrasts |
| `results/gradients.csv` | First-step marker gradient diagnostics |
| `results/runs.csv` | Per-run learning times |
| `results/summary.json` | Machine-readable summary |
| `results/reference.json.gz` | Frozen reference for `check.py` |
| `results/final/` | Earlier full-study artefacts (figures + verification) |

## Quick check (no GPU needed if runs already saved)

```sh
cd option_attention_path
python check.py
python check.py --extensions
```

```sh
make report   # rebuild report.pdf
make lab      # open attention.ipynb
```

Python 3.11+, PyTorch, NumPy, Pandas, SciPy, Matplotlib — see `requirements.txt`.
