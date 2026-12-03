# A short path is not a strong path

Proposal for the COMP0090 group report. We test the claim in Vaswani et al. (2017), Section 4, that shorter paths between positions make long-range dependencies easier to learn.

**Start here:** [`docs/proposal.pdf`](docs/proposal.pdf) (source in `docs/proposal.tex`). It has the claim and its reception, related work, the theory, the experimental design, all results with uncertainty, limits, a plan for the 4-page LNCS report and a suggested split of work.

- `final_experiment.py`, `extensions.py`, `final_theory.py`: main study, extra grids and float64 checks.
- `verify_all.py`: recomputes every quoted number from `results/final/` and fails on any mismatch (`--replay` also retrains three runs).
- `plot_final_en.py`: figures in English (`results/final/en/`).
- `REPORT_FINAL.md`, `EXECUTIVE_SUMMARY.md`: longer notes in Spanish with every source linked.
- `experiment.py`, `sensitivity.py`, `analyze.py`, `verify_gradients.py`, `REPORT.md`: earlier pilot.

Needs Python with PyTorch, NumPy, SciPy and Matplotlib. Everything runs on CPU.

```sh
cd option_attention_path
python verify_all.py        # checks the saved numbers in a few seconds
python plot_final_en.py     # redraws the figures
```

`../shift_invariance/` holds the earlier BlurPool pilot (Zhang 2019) summarised in Appendix A of the proposal. Model weights and shift grids are not committed.
