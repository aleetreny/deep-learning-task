# When Does a Steerable CNN Guarantee Invariant Galaxy Classification?

[![Paper (Springer LNCS PDF)](https://img.shields.io/badge/Paper-Springer%20LNCS%20(9%20pp)-b31b1b.svg)](paper/COMP0090_Option2_MiraBest.pdf)
[![Python 3.11](https://img.shields.io/badge/Python-3.11.16-3776AB.svg)](requirements.txt)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15.0-EE4C2C.svg)](requirements.txt)
[![e2cnn 0.2.3](https://img.shields.io/badge/e2cnn-0.2.3-4B8BBE.svg)](requirements.txt)

Reproducible code, stage-wise equivariance audit, multi-seed 5-fold cross-validation, frozen-trunk controls, persisted per-galaxy prediction logs, and Springer LNCS report for our **UCL COMP0090 (Introduction to Deep Learning)** investigation of rotation invariance in $E(2)$-steerable CNNs on the **MiraBest** radio galaxy catalogue.

---

## Key Findings at a Glance

Auditing Scaife & Porter's public implementation ([`as595/E2CNNRadGal`](https://github.com/as595/E2CNNRadGal/tree/90d104b3437f0881e718087d535479816efcb76f), commit `90d104b3`) exposes two concrete mechanisms where exact discrete $D_4$ invariance is lost before we train a single new model:

1. **Unconstrained spatial flattening (`models.py` lines 155–230; flatten at line 223):** `GroupPooling` collapses only orientation fibres, leaving a $16 \times 36 \times 36$ spatial grid flattened straight into a dense MLP ($2{,}498{,}774$ head weights vs.\ $8{,}514$ convolutional weights in $D_4$). By Proposition 1 ($P_g^\top w_{j,c} = w_{j,c}$), unconstrained flattening forfeits the architectural invariance guarantee.
2. **One-pixel asymmetric padding inside stride-2 pooling (`main.py` lines 50–61, 88):** padding native $150 \times 150$ MiraBest cutouts to $151 \times 151$ changes the pre-pooling feature map from odd ($147$) to even ($148$), breaking stride-2 reflection parity internally at `Pool1` with a **$2.34 \times 10^6\times$ equivariance jump** (restored to $1.20 \times 10^{-7}$ on the exact same $N=4$ batch under a stride-1 control).

Restoring native $150 \times 150$ parity and comparing five readout heads on all **833 MiraBest Confident** galaxies (plus **389 Uncertain** galaxies) shows:

| Setting ($N=833$ Confident) | Head | Acc (%) | Exact $D_4$ Flips | 32-view PIL Flips | Exact Logit NLL |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **End-to-End 5-Fold CV (`2B`, seed 0)** | Vanilla Ctrl (Blur+$O_2$) | 91.84 | 111 (13.3%) | 165 (19.8%) | 0.239 |
| | $D_4$ Flatten (native 150) | 90.88 | 82 (9.8%) | 131 (15.7%) | 0.226 |
| | $D_4$ GAP (Table 4 spec) | 80.67 | **0 (0.0%)** | 99 (11.9%) | 0.446 |
| | $D_4$ Global-6Stat ($21{,}974$p) | 84.63 | **0 (0.0%)** | 117 (14.0%) | 0.359 |
| | $D_4$ OrbitPerm $K=6$ ($21{,}974$p) | 86.07 | **0 (0.0%)** | 71 (8.5%) | 0.309 |
| | **$D_4$ Radial $K=6$ ($21{,}974$p)** | **88.00** | **0 (0.0%)** | **47 (5.6%)** | **0.298** |
| **3-Seed Mean $\pm$ SD ($2{,}499$ evals/head)** | $D_4$ Global-6Stat | $85.23 \pm 0.52$ | **0 / 2,499** | $13.97 \pm 0.60\%$ | 0.348 |
| | $D_4$ OrbitPerm $K=6$ | $86.99 \pm 0.80$ | **0 / 2,499** | $8.80 \pm 0.30\%$ | 0.305 |
| | **$D_4$ Radial $K=6$** | **$87.92 \pm 0.49$** | **0 / 2,499** | **$5.56 \pm 0.14\%$** | **0.306** |
| **Frozen Flatten Trunk (`Matched-2B`, $\sim 300$ steps)** | $D_4$ Radial $K=6$ | 88.00 | **0 (0.0%)** | 59 (7.1%) | 0.286 |
| **Frozen Flatten Trunk (`2C`, $\sim 3.4\text{k}$ 8-view steps)** | $D_4$ Flatten | 91.00 | 91 (10.9%) | 179 (21.5%) | 0.351 |
| | $D_4$ OrbitPerm $K=6$ | 89.08 | **0 (0.0%)** | 115 (13.8%) | 0.296 |
| | **$D_4$ Radial $K=6$** | **91.60** | **0 (0.0%)** | **57 (6.8%)** | **0.251** |

<p align="center">
  <img src="paper/figures/fig1_morphology_and_layer_audit.png" width="85%" alt="Stage-wise exact D4 audit" /><br/>
  <img src="paper/figures/fig2_pareto_and_crossed_trunks.png" width="85%" alt="Accuracy-stability Pareto frontier and frozen-trunk ablations" />
</p>

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── experiments/
│   ├── MiraBest.py                            # MiraBest dataset loader (Zenodo DOI: 10.5281/zenodo.4288837)
│   ├── run_option2_final.py                   # 2A audit, 2B 5-fold CV, 2C crossed frozen trunks, Uncertain & D16 Global-6Stat
│   ├── run_p1_controls.py                     # Equal-batch N=4 stride-1 audit, OrbitPerm K=6, Matched-2B frozen control
│   ├── run_p1_multiseed.py                    # 2 additional independent seeds (3 seeds × 5 folds = 2,499 evals/head)
│   ├── audit_all_tables.py                    # Standalone deterministic CSV-to-table verifier (< 5s, no retraining)
│   ├── generate_figures.py                    # Vector PDF + PNG figure generator from persisted CSVs
│   ├── option2_test2d_d16_orig_split.csv      # D16 104-galaxy sensitivity split metrics
│   └── final_option2/                         # All persisted per-galaxy CSV logs + environment_metadata.json
└── paper/
    ├── COMP0090_Option2_MiraBest.pdf          # Final compiled Springer LNCS report (4 + 4 + 1 = 9 pages)
    ├── COMP0090_Option2_MiraBest.tex          # Official llncs.cls LaTeX source
    ├── references.bib                         # 17 verified BibTeX references
    ├── llncs.cls / splncs04.bst               # Official Springer LNCS template files
    └── figures/                               # Vector PDFs and PNG previews for Figs. 1–3
```

---

## Quick Verification (No Retraining Required, < 5 Seconds)

Every number in Tables 1–4 of the paper can be deterministically recomputed directly from the persisted per-galaxy prediction logs in `experiments/final_option2/`:

```bash
python3.11 -m venv .venv_opt2
source .venv_opt2/bin/activate
pip install -r requirements.txt

# Recompute all tables (exact logit NLL, analytical conditional bootstrap 95% CIs, exact McNemar + Holm, 3-seed summary)
python experiments/audit_all_tables.py
```

To regenerate all vector figures from the saved CSVs (requires local MiraBest cache for the two sample cutouts in Fig. 1a–b; auto-downloaded on first run):

```bash
python experiments/generate_figures.py
```

---

## Full End-to-End Reproduction

All experiments were executed with **Python 3.11.16**, **PyTorch 2.15.0**, **NumPy 1.26.4** (`<2.0` required by `e2cnn==0.2.3`), and **e2cnn 0.2.3** on Apple Silicon MPS (with automatic CPU fallback). The MiraBest dataset (`10.5281/zenodo.4288837`, MIT licence) is fetched automatically by `experiments/MiraBest.py` into `data/mirabest/`.

```bash
# 1. Untrained stage-wise parity audit only (2A, ~2 min)
python -c "import sys; sys.path.insert(0,'experiments'); from MiraBest import MBFRConfident; from run_p1_controls import run_p1_equal_n4_audit; ds=MBFRConfident('data/mirabest',train=False,download=True); run_p1_equal_n4_audit(ds.data[:,:,:,0])"

# 2. Primary 5-fold CV + 2C crossed frozen trunks + Uncertain + D16 Global-6Stat (~43 min on MPS)
python experiments/run_option2_final.py

# 3. Mechanistic controls: OrbitPerm K=6 + Matched-2B frozen-trunk control + N=4 stride-1 audit (~22 min on MPS)
python experiments/run_p1_controls.py

# 4. Multi-seed replication across 2 additional independent seeds (~35 min on MPS)
python experiments/run_p1_multiseed.py
```

---

## Acknowledgements

- Audited reference code: [`as595/E2CNNRadGal`](https://github.com/as595/E2CNNRadGal/tree/90d104b3437f0881e718087d535479816efcb76f) (Scaife & Porter, MNRAS 2021) and [`e2cnn==0.2.3`](https://github.com/QUVA-Lab/e2cnn) (Weiler & Cesa, NeurIPS 2019).
- Dataset: **MiraBest** radio galaxy catalogue (Porter & Scaife, RASTI 2023; Zenodo `10.5281/zenodo.4288837`).
