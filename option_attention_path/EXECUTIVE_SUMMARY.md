# COMP0090 · Topic recommendation

**Yes. Let's take Vaswani et al.'s claim about short paths and learning long-range dependencies.** A direct link lets information arrive in one hop, but its weight, the competition between keys and the way parameters are updated decide how fast the model learns to use it. In the LSTM, changing the gate initialisation was enough to recover long-distance retrieval with the same graph. [Paper, NeurIPS 2017, §4](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=6).

<!-- BEGIN VERIFIED NUMBERS -->

- **More distractors, same hop.** With rates tuned per condition, the delay in steps was 45.0 [−56.3, 113.8] with Adam and 311.2 [263.7, 381.3] with SGD.
- **Intervention on the marker gradient.** At a fixed rate and with the forward pass untouched, the change in the long context was −2.5 [−7.5, 0.0] with Adam and −25.0 [−33.8, −16.2] with SGD. The SGD change recovered 6.2% of the delay at a fixed rate.
- **Associative recall.** The cost of adding distractor keys was 25.0 [25.0, 25.0] with Adam and 137.5 [127.5, 147.5] with SGD.

Brackets give 95% percentile intervals for paired differences in restricted mean steps.

<!-- END VERIFIED NUMBERS -->

The result worth defending in class is the partial rescue. With SGD, boosting the marker gradient recovers only a small part of the long-context delay, and Adam already makes up almost all of the size of that first step. The tuned Adam comparison is sensitive to the distance and to the chosen rate. Shared routes and later competition remain open as explanations.

The literature already shows dilution under softmax and proposes logarithmic temperature and sparse attention. What the group adds is the contrast that measures how much learning is recovered by intervening only on the marker gradient, with a reverse control and an independent check on associative recall. [Hahn](https://aclanthology.org/2020.tacl-1.11/) · [Hoffmann et al.](https://proceedings.mlr.press/v235/hoffmann24a.html) · [Vasylenko et al.](https://openreview.net/pdf/69c97d1b2a0347f521c8e70a59a95ade4ba8c314.pdf).

For the LNCS report, centre the text on one derivation, the tuned and fixed-rate factorial, and the two-way intervention. Keep the positional grid and the scalar control in figures or supporting material. The thing most likely to cost marks is presenting a synthetic task trained from random initialisation as a verdict on Transformers and LSTMs in general. [Full notes](REPORT_FINAL.md).
