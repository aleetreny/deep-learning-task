# A short path is not a strong path

UCL COMP0090 (Introduction to Deep Learning) group project. We test the claim in Vaswani et al. (2017), Section 4, that shorter paths between positions make long-range dependencies easier to learn.

- [`option_attention_path/`](option_attention_path/): proposal, code, saved results and verification for the attention path-length study, including the standalone LSTM experiment. Start with [`option_attention_path/README.md`](option_attention_path/README.md).
- [`shift_invariance/`](shift_invariance/): the earlier BlurPool pilot (Zhang 2019), summarised in Appendix A of the proposal.

Everything runs on CPU.

```sh
pip install -r requirements.txt
cd option_attention_path
python verify_all.py        # checks the saved numbers in a few seconds
python plot_final.py        # redraws the figures
```
