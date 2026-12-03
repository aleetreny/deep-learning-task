# Short paths, shared credit

**COMP0090 investigation notes · 3 December 2026**

These are the long-form notes behind `docs/proposal.pdf`. Every number between the `VERIFIED NUMBERS` markers is regenerated from the saved runs by `verify_all.py`, which fails if the text and the data disagree.

## 1. Claim and decision

**We recommend this topic.** The claim is influential, specific to deep learning, and allows a controlled test that a general benchmark cannot give. The defensible result is a **refinement**. A short path avoids chaining many temporal transformations, but how easily a model learns also depends on how much credit the relevant input receives, on how that credit changes when distractors are added, and on what update the optimiser applies. With softmax attention, distractors can cost learning time even when the relevant edge stays direct. In an LSTM, the initial gate biases can completely change whether a long distance is learnable, with the same graph.

In §4, Vaswani et al. write: “The shorter these paths between any combination of positions in the input and output sequences, the easier it is to learn long-range dependencies”. Their Table 1 compares \(O(1)\) for global attention with \(O(n)\) for recurrence, as a worst case over pairs of positions. The text presents path length as **one factor**, and the paper's translation results evaluate a complete system. We test a stronger, checkable reading, namely that a path of fixed length is enough to keep learning easy as distractors are added. [NeurIPS 2017, §4 and Table 1](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=6).

### Reception

| Source | Passage and what it implies |
|---|---|
| Zhang et al., *Dive into Deep Learning* | Edition v1.0.3, §11.6.2: “a shorter path between any combination of sequence positions makes it easier to learn long-range dependencies”. This is the direct reception of the claim, and it again cites Hochreiter et al. The later web edition discusses information flow in windowed and global attention. [Versioned text](https://github.com/d2l-ai/d2l-en/blob/v1.0.3/chapter_attention-mechanisms-and-transformers/self-attention-and-positional-encoding.md#comparing-cnns-rnns-and-self-attention) · [Web edition, §10.6](https://d2l.ai/chapter_attention/windowed-linear-attention.html). |
| Prince, *Understanding Deep Learning* | §12.11, p. 232: “Since every input embedding interacts with every other, it can describe long-range dependencies in text.” The verb “describe” points to representational capacity, while our estimand is the time needed to learn a specific retrieval. [Author's edition](https://github.com/udlbook/udlbook/releases) · [2023 edition page](https://anthology-of-data.science/resources/prince2023udl.pdf#page=246). |
| Bishop and Bishop, *Deep Learning: Foundations and Concepts* | §12.1.9, p. 371: “learn long-range dependencies just as effectively as short-range dependencies”, in the discussion of equivariance without positions. §12.2.6, p. 382, also mentions “signal paths that grow linearly with the number of steps”. For a position-free terminal readout, equality across distances at fixed length is a good prediction. Extending the statement to every recurrent design needs the caveat of skips and dilations. [Springer, ch. 12](https://doi.org/10.1007/978-3-031-45468-4_12) · [Authors' web edition](https://www.bishopbook.com/). |
| Jurafsky and Martin, *Speech and Language Processing*, 3rd ed. draft | Introduction to ch. 8, August 2025 edition: “helping the model learn how tokens relate to each other over large spans”. It gives the motivation in the causal setting and says nothing about ease of learning as the number of candidates changes. [Versioned edition, start of ch. 8](https://web.stanford.edu/~jurafsky/slp3/ed3book_aug25.pdf#page=179). |

## 2. Literature and novelty

The works are grouped by the question they answer. For each one we checked the passage, result or abstract that supports our reading. Preprint and proceedings dates are given where they matter for attribution.

### From recurrence to short paths

| Source | What it establishes and what it anticipates |
|---|---|
| Hochreiter, 1991 thesis, and Hochreiter et al., 2001 chapter | The thesis studies error decay when a recurrent net is unrolled. The chapter presents the product of Jacobians and the tension between keeping robust memory and learning. It is the source Vaswani cites in the NeurIPS version. JKU catalogues the chapter manuscript in 2000 and Wiley dates the volume 2001. [Thesis, institutional catalogue](https://www.jku.at/en/institute-for-machine-learning/research/publications/older/) · [Authors' chapter](https://people.idsia.ch/~juergen/gradientflow/) · [Wiley, ch. 14](https://www.wiley.com/en-us/shop/general-introductory-electrical-electronics-engineering/a-field-guide-to-dynamical-recurrent-networks-p-9780780353695). |
| Bengio, Simard and Frasconi, 1994 | They formalise why gradient descent struggles with long dependencies in recurrent models, and the tension with pulling states into stable memory. The problem affects optimisation even when a useful representation exists. [IEEE](https://doi.org/10.1109/72.279181). |
| Hochreiter and Schmidhuber, 1997, and Gers, Schmidhuber and Cummins, 2000 | The original LSTM introduces the *constant error carousel* and controls access and readout with gates. The later work adds an adaptive forget gate, needed to reset memory on continuous streams. The \(f_t\) product in our model refers to this later cell. Both anticipate the distinction between length and effective transmission. [Original LSTM](https://doi.org/10.1162/neco.1997.9.8.1735) · [Forget gate](https://doi.org/10.1162/089976600300015015). |
| Jozefowicz, Zaremba and Sutskever, 2015 | An initial forget bias of one improves their LSTM baseline and closes the gap with the GRU in their comparison. This makes initialisation a necessary control when interpreting the standard LSTM. [ICML](https://proceedings.mlr.press/v37/jozefowicz15.html). |
| Tallec and Ollivier, 2018 | They derive gates from invariance to time rescaling and propose initialising the biases with time scales chosen before training. This anticipates our intervention on recurrent memory. [ICLR](https://openreview.net/forum?id=SJcKhk-Ab). |
| Le et al., 2015, and Arjovsky et al., 2016 | IRNN initialises the recurrence with the identity in a ReLU network. Unitary RNNs use norm-preserving dynamics in the linear part. Both show one can intervene on propagation without shortening the recurrence. Nonlinearities also contribute to the Jacobian. [IRNN](https://arxiv.org/abs/1504.00941) · [Unitary RNN, ICML](https://proceedings.mlr.press/v48/arjovsky16.html). |
| Lin et al., 1996, Koutník et al., 2014, and Chang et al., 2017 | In NARX networks, delayed feedback lines provide shortcuts. Clockwork RNNs update groups at different rates. Dilated RNNs add multi-scale skips and define a recurrent path-length metric. These designs limit Table 1's comparison to the local recurrence it describes. [NARX](https://clgiles.ist.psu.edu/papers/IEEE.TNN.long.term.dependencies.NARX.pdf) · [Clockwork, ICML](https://proceedings.mlr.press/v32/koutnik14.html) · [Dilated RNN, NeurIPS](https://arxiv.org/abs/1710.02224). |
| Van den Oord et al., 2016, and Kalchbrenner et al., 2016–17 | WaveNet widens the causal receptive field with dilations. ByteNet stresses logarithmic paths in convolutional translation. Vaswani cites ByteNet directly for the dilated case and also discusses ConvS2S and the Extended Neural GPU. WaveNet is a technical precursor, while the reference in §4 is ByteNet. [WaveNet](https://arxiv.org/abs/1609.03499) · [ByteNet](https://arxiv.org/abs/1610.10099) · [Original §4](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf#page=7). |
| Zucchet and Orvieto, 2024 | Making recurrent memory long-lived can make the output very sensitive to the parameters, even without exploding gradients. Keeping one gradient branch alive helps explain the chrono effect and leaves the conditioning of the problem open. [NeurIPS](https://papers.nips.cc/paper_files/paper/2024/hash/fbb07254ef01868967dc891ea3fa6c13-Abstract-Conference.html). |

### Dispersion, normalisation and selectivity

| Source | What it establishes and what it anticipates |
|---|---|
| Alon and Yahav, 2021, and Topping et al., 2022 | *Over-squashing* describes information from many nodes compressed into fixed-size vectors. Topping et al. link sensitivities through Jacobians to geometric bottlenecks. Having a path is compatible with small sensitivity. [Alon and Yahav](https://arxiv.org/abs/2006.05205) · [Topping et al.](https://arxiv.org/abs/2111.14522). |
| Di Giovanni et al. and Black et al., 2023 | They relate the phenomenon to commute time and effective resistance respectively. Width, depth and structure all count. In our graph a direct edge coexists with many candidates in the denominator. The GNN bounds are derived under their own aggregation rules. [Di Giovanni et al.](https://proceedings.mlr.press/v202/di-giovanni23a.html) · [Black et al.](https://proceedings.mlr.press/v202/black23a.html). |
| Barbero et al., 2024, *Transformers need glasses!* | They analyse loss of sensitivity and representational collapse for specific sequences under causal attention. Every earlier position can be one hop from the final token in the full causal graph. This precedent already establishes that a direct connection can carry little signal. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b1d35561c4a4a0e0b6012b2af531e149-Abstract-Conference.html). |
| Dong et al., 2021, Noci et al., 2022, and Zhai et al., 2023 | Dong proves rank collapse with depth for pure attention. Noci relates collapse, Q/K gradients at initialisation and residual scaling. Zhai documents training instability with pathologically low entropy, the opposite extreme of very diffuse attention. Per-parameter norms can change differently. [Dong](https://proceedings.mlr.press/v139/dong21a.html) · [Noci](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ae0cba715b60c4052359b3d52a2cff7f-Abstract-Conference.html) · [Zhai](https://proceedings.mlr.press/v202/zhai23a.html). |
| Hahn, 2020 | Lemma 5 bounds by \(O(1/n)\) the effect of replacing one symbol in softmax attention at fixed depth, under his assumptions. It directly precedes our sensitivity bound. The local Jacobian and the time to threshold are different estimands. [TACL](https://aclanthology.org/2020.tacl-1.11/). |
| Chiang and Cholak, 2022, and Veličković et al., 2025 | The first scale logits by \(\log n\) to extrapolate *FIRST* and in translation. The second formalise dispersion as the size of a problem that needs sharp decisions grows, and test adaptive temperature at inference. Both precede the remedy. [ACL](https://aclanthology.org/2022.acl-long.527/) · [Softmax is not Enough](https://arxiv.org/abs/2410.01104). |
| Nakanishi, 2025, and S. Chen et al., 2025–26 | Scalable-Softmax uses a learned scale multiplied by \(\log n\). Chen studies critical attention scales and forward and backward propagation for specific key distributions, and a later paper from the group analyses continuous random keys. The equal-margin case in §3 is a control derived here, with an explicit regime and a separate learning cost. [SSMax](https://arxiv.org/abs/2501.19399) · [Critical scaling](https://arxiv.org/html/2510.05554v2) · [Random keys](https://arxiv.org/abs/2605.08505). |
| Vasylenko et al., 2026 | They compare softmax, SSMax and sparse attention. The backpropagation diagnostic in delayed copying (§3.3 and appendix D.3) already links dispersion to weakened gradients. It is one of the closest precedents, including associative recall and extrapolation. [ICLR, camera-ready](https://openreview.net/pdf/69c97d1b2a0347f521c8e70a59a95ade4ba8c314.pdf). |
| Hoffmann et al. and Wang et al., 2024 | Hoffmann links plateaus in two-step tasks to diffuse attention and weak indicator gradients, and tests sharpening attention during training. Wang proves that sparse selection can be learned under their positional encoding and conditions. Both stop us from claiming the selection-learning mechanism. [Hoffmann, §5](https://proceedings.mlr.press/v235/hoffmann24a.html) · [Wang](https://proceedings.mlr.press/v235/wang24ca.html). |
| Kingma and Ba, 2015 | Adam normalises each coordinate by the second moment. Compensating for the size of the marker gradient is a prediction of the algorithm itself. Measuring the delay that remains after compensation is the experimental question. [Adam, §2](https://arxiv.org/abs/1412.6980). |

### Position, circuits and memory tasks

| Source | What it establishes and what it anticipates |
|---|---|
| RoPE, ALiBi and Kazemnejad et al., 2023 | RoPE makes scores depend on the offset through rotations of Q and K. ALiBi penalises distant keys in the logits. Kazemnejad compares length extrapolation across encodings and studies positional signals that emerge with a causal mask. The patterns depend on the task, the position and training. [RoPE](https://arxiv.org/abs/2104.09864) · [ALiBi](https://arxiv.org/abs/2108.12409) · [Kazemnejad et al.](https://arxiv.org/abs/2305.19466). |
| Liu et al., *Lost in the Middle* | Moving the evidence inside the context of already-trained models changes performance. This motivates varying position and length separately. Our training at fixed distance and the transfer test measure a related but narrower phenomenon. [TACL](https://arxiv.org/abs/2307.03172). |
| Olsson et al., 2022, Reddy, 2024, Bietti et al., 2023, and Singh et al., 2024 | Olsson links induction heads to learning transitions. Reddy studies abrupt emergence in in-context classification. Bietti separates global bigram statistics from later induction. Singh intervenes on induction-head subcircuits during training. A label visible inside a single token lets our task be solved without that circuit. [Olsson](https://arxiv.org/abs/2209.11895) · [Reddy](https://arxiv.org/abs/2312.03002) · [Bietti](https://arxiv.org/abs/2306.00802) · [Singh](https://proceedings.mlr.press/v235/singh24c.html). |
| Zucchet et al., 2023–25 | In gated recurrent networks the optimiser can learn a construction equivalent to linear attention. In *The emergence of sparse attention*, the data distribution and repetition change how long selectivity takes to form, with a check on associative recall. This precedes the link between distribution, attention and learning speed. [Gated recurrent neural networks discover attention](https://arxiv.org/abs/2309.01775) · [Emergence, NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/323b34ddc3b1787a685f4664d8dbb76c-Abstract-Conference.html). |
| Arora et al., 2023, and Jelassi et al., 2024 | *Zoology* introduces MQAR to separate recall costs between architectures. Jelassi proves copying advantages over fixed-state models in their framework. Here each key and value share a position as two fields, and independent pairs are queried. The intermediate task checks that the effect transfers without an explicit marker. [Zoology](https://arxiv.org/abs/2312.04927) · [Repeat After Me](https://arxiv.org/abs/2402.01032). |
| Tay et al., ICLR 2021, and Amos et al., ICLR 2024 | LRA measures performance on long sequences. Amos et al. show that initialisations informed by the task data change the relative ranking and bring Transformers and SSMs closer. Our comparison from random initialisation measures how vulnerable early learning is in a controlled regime. [LRA](https://arxiv.org/abs/2011.04006) · [Never Train from Scratch](https://proceedings.iclr.cc/paper_files/paper/2024/hash/07cf32cf61224da628157b7ed0ce994a-Abstract-Conference.html). |

**Defensible novelty.** The \(1/n\) scaling, dispersion, the temperature effect and selection plateaus all have direct precedents. What this work adds is a measurement, at fixed distance and with rates tuned on separate seeds, of how much learning time changes when competitors are added. The two-way intervention on a single parameter tied to the target, and the control that crosses forward scaling with derivative scaling, separate predictions that the short-path metaphor leaves open. These are contributions of experimental identification in this generator. Within the scope of our search we can say that the sources reviewed anticipate the mechanism, without claiming universal priority for the design.

## 3. Derivations and a quantitative prediction

### One attention head and its residual

Let \(n\) be the number of context tokens, \(N=n+1\) if the final query is also a key, \(d\) its distance to the target \(i\), and \(h\) the head dimension. For \(b_j=q^\top W_K x_j/\sqrt h\), \(a_j=\mathrm{softmax}(\beta b)_j\), \(v_j=W_Vx_j\) and \(z=\sum_j a_jv_j\), we differentiate with respect to the occurrence \(x_i\) holding the query fixed:

\[
\frac{\partial z}{\partial x_i}
=a_i\left[W_V+\frac{\beta}{\sqrt h}(v_i-z)(q^\top W_K)\right].
\]

This follows from \(\partial z/\partial(\beta b_i)=a_i(v_i-z)\). The value signal passes with weight \(a_i\), and the key signal also depends on how far the value is from the aggregated mean. If \(|b_j|\le B\) and \(\beta\) is fixed, then \(\exp(-2\beta B)/N\le a_i\le\exp(2\beta B)/N\). With bounded projections, values and downstream derivatives, the Jacobian of the occurrence is \(O(1/N)\). A \(\Theta(1/N)\) scale for the norm requires the bracket and its projection through the loss to be non-degenerate. With uniform logits and a non-degenerate V route it is exactly \(1/N\). In the one-layer position-free block, the discrete vocabulary fixes a finite set of pre-normalisation representations given the initial weights, and therefore a finite set of logits.

LayerNorm is applied per token and adds its Jacobian on the right. The query's residual does not depend on \(x_i\) when differentiating with respect to an earlier input occurrence. The Jacobians of the residual MLP and the readout act on the left. Summing over heads can reinforce or cancel. The gradient of a shared parameter is a sum of routes from many tokens. The gradient of the marker vector is the mean over examples of the gradients of the marked occurrence, because the vector is used once per sequence. Batch averaging and clipping add further factors.

The terminal readout is invariant to jointly permuting value–marker pairs. Without positions or earlier mixing, physical distance disappears for the same multiset, and disappears in distribution if exchangeable tokens are resampled. With ALiBi and uniform content logits, the mass is \(e^{-m d}/\sum_{r=0}^{n}e^{-m r}\). Every fixed positive slope penalises distance, and the denominator converges to a constant. With RoPE the logit includes \(q^\top R_{i-t}k\), with \(R\) orthogonal, so changing the distance changes the logit for specific vectors. An ideal isotropic, independent initialisation can remove this marginal dependence, although correlations between positions remain. Learned absolute and sinusoidal encodings change the content before Q, K and V. In all of them there is a direct edge to the query.

### Two layers

With \(H^{(1)}\) the intermediate state and \(y_t\) the output, \(\partial y_t/\partial x_i=\sum_j(\partial y_t/\partial H_j^{(1)})(\partial H_j^{(1)}/\partial x_i)\). The routes \(j=i\) and \(j=t\) can use a residual and one attention edge. The rest need two edges and add up as matrices, with possible cancellations. With two global layers, fixed depth, and bounded logits and pointwise operators, the two-edge routes contribute at most \(O(N\cdot N^{-2})\), so the off-diagonal total is bounded by \(O(1/N)\). Permutation equivariance survives in the two global layers. A causal mask in the first layer can already make its states depend on order.

For roughly uniform attention in a causal first layer, with indices \(0,\ldots,n\) and \(i=n-d\), the bound for routes through other positions is proportional to \(\frac1N\sum_{j=i+1}^{n-1}1/(j+1)\). At fixed distance this is \(O(d/N^2)\). If the target is at the start, the sum can reach \(O(\log N/N)\). The residual keeps \(O(1/N)\) routes open. We checked with VJPs that the contributions of the intermediate positions add up to the total gradient in the causal and global blocks of the experiment. The asymptotic argument needs the boundedness assumptions, including for the Q route through the query state.

### LSTM and chrono

In \(c_t=f_t\odot c_{t-1}+i_t\odot \tilde c_t\) the direct branch \(c_i\to c_t\) contributes \(\operatorname{diag}(\prod_{r=i+1}^{t}f_r)\). If a coordinate has \(f_r=f<1\), its attenuation is \(f^d\). The full Jacobian adds routes through the hidden state, the derivatives of the gates and the candidate, the input to the state and the readout. The forget product is exact for the direct branch or for frozen gates. The chrono initialisation we use draws \(U\sim\mathcal U(1,24)\), \(b_f=\log U\) and \(b_i=-b_f\), combining the two biases that PyTorch adds. If the biases dominate, \(f=U/(1+U)\), \(i_t\simeq1/(1+U)\), and the direct branch decays like \((1+1/U)^{-d}\simeq e^{-d/U}\) for large \(U\). It keeps memory and also lowers the initial write weight. The same distribution of time scales is used for the whole grid.

### Temperature and optimiser

With \(M=N-1\) distractors at a common margin \(\Delta\) below the target, \(a_*=[1+M e^{-\beta\Delta}]^{-1}\). For \(\beta=\gamma\log M\) there is a transition at \(\gamma\Delta=1\): mass goes to zero below it, is \(1/2\) at the boundary and goes to one above it. The derivative with respect to \(\Delta\) is \(\beta a_*(1-a_*)\), which is \(\beta/4\) at the boundary and can fall again through saturation past it. With heterogeneous margins, \(M e^{-\beta\Delta}\) is replaced by \(\sum_j e^{-\beta\Delta_j}\). If a distractor key has a larger logit, raising \(\beta\) favours it. The training scale \(\beta(n)=\log(n+1)/\log 33\) is fixed per length and equals one in the short context. The conditional formula separates sharpening an existing margin from creating one.

Adam with bias correction uses \(-\eta g/(|g|+\epsilon)\) per coordinate in its first step. Rescaling the whole history of a coordinate by a positive constant is the same as replacing \(\epsilon\) by \(\epsilon/c\), as long as the gradient sequence is the same. A longer context can change directions and correlations, and the trajectory of the shared parameters can change too. A marker update-norm ratio close to one measures partial compensation. The diagnostic \(\|\bar g\|/\sqrt{E\|g-\bar g\|^2}\) summarises signal against spread within a batch. A single batch per seed has limited resolution for characterising training noise.

**Falsifiable prediction in an isolated system.** We fix values \(v_*=1\), \(v_j=0\), zero distractor logits and one trainable margin \(s\) starting at zero. The loss is \(\frac12(1-p)^2\) with \(p=e^s/(M+e^s)\). The event is \(p\ge 1/2\), i.e. \(s\ge\log M\). The gradient is \(-p(1-p)^2\).

- With SGD, for \(0\le s\le\log M\), multiplying the gradient magnitude by \(e^{-s}\) gives \(M^2/(M+e^s)^3\in[1/(8M),1/M]\). By the mean value theorem, the decrease of \(e^{-s}\) in each step before the event, including the crossing, is between \(\eta e^{-\eta}/(8M)\) and \(\eta/M\). At a fixed rate the time is \(\Theta(M/\eta)\).
- With Adam and \(\beta_1^2<\beta_2\), the ratio of the bias-corrected moments is bounded above by a constant through Cauchy–Schwarz. Before the crossing, the magnitude of every earlier gradient is at most \(32/27\) times the current one: \(p(1-p)^2\) rises up to \(p=1/3\), and at \(p=1/2\) keeps \(27/32\) of its maximum. The first moment contains at least the current term with weight \(1-\beta_1\). If \(\epsilon\ll 1/M\), the update magnitude is bounded below by a constant times \(\eta\), and the time is \(\Theta(\log M/\eta)\). With a fixed \(\epsilon>0\) the range of validity is finite. The float64 control checks the derivative and the times for the scalar loss. These laws belong to that system, whose readout, competition and gradient direction are fixed.

## 4. Protocol and audit

- **Marker task.** Eight equiprobable values and a final query. The token at distance \(d\) carries the only marker and its value is the label. When \(n\) varies at fixed \(d\), the same suffix is coupled for each seed and example. The physical length grows with the number of visible competitors. As an algebraic control, if the added prefix is masked, the readout logits match the short sequence in double precision and the gradient to that prefix is zero. The vocabulary is fixed. The designs block \(n\) and \(d\) independently.
- **Audited pilot.** The pilot chose rates between two options with a single seed and two corners that change \(n\) and \(d\) at the same time. The later factorial design crossed both factors separately and used fresh seeds. The no-marker test keeps information about the multiset of values, which includes the label, so 12.5% is the reference for a uniform prediction and comparing against it does not on its own identify a positional shortcut. There is also a transfer test to a new distance with the same vocabulary and length. The two causal layers model mixes order and depth when compared with one layer, which motivates its global control at equal depth.
- **Final tuning.** Primary grid \(n\in\{32,128\}\), \(d\in\{4,24\}\). Fresh fixed-rate attention grid \(n\in\{32,64,128\}\), \(d\in\{4,12,24\}\). The rate is chosen per cell and optimiser by the sum of truncated times, breaking ties by final validation loss and then the smaller rate. Adam uses 0.003 / 0.01 / 0.03 / 0.06. SGD uses 0.1 / 0.4 / 1.2 / 2.4. The second grid, the positional variants and the mechanism controls use reference rates 0.01 and 0.4. Tuning and evaluation use different initialisations and data. Within each cell, event validation and the final test use separate generators. The same seed label pairs initialisation and data across comparable conditions.
- **Architectures.** Attention with two heads and total width 24, pre-norm LayerNorm, residual, MLP and terminal readout. An LSTM of width 22 that also processes the query. We test learned absolute, sinusoidal, RoPE and ALiBi encodings, and two blocks that are both global or have a causal first block. The positional model can learn a shortcut because \(d\) is fixed in training, and the absolute encoding also adds parameters. The test outside the training distance is computed per variant, with the same seeds, sizes and rates as the exploratory extension.
- **Interventions.** To boost only the marker we multiply its gradient after clipping by \(129/33\) in the long context. The reverse control applies \(33/129\) in the short context. Each pair has the same rate, forward pass and initialisation. The temperature controls cross \(\beta(n)\) in the forward pass with the factor applied to the gradient through Q/K. The forward-only control uses the temperature in the output and cancels its direct factor in the derivative with a hook. The backward-only control leaves the attention distribution untouched at a fixed state and rescales Q/K before clipping. These are counterfactuals of the algorithm, with trajectories that differ after updates. Chrono changes the input and forget gates. The pilot includes a control that changes only the forget bias.
- **Multi-query associative recall.** Four queries chosen without replacement from the 24-position suffix. Keys are distinct within each sequence, drawn from a fixed dictionary of 256 normalised random vectors, with eight independent values. Key and value share a position as two fields. Keys, values and queries in the suffix are coupled across lengths. The model learns the query and key projections that share the fixed dictionary. Accuracy is measured per query. This turns the selection of a visible marker into a match between representations, and avoids an induction circuit that would first have to join adjacent tokens.
- **Estimand.** Batch 32, global norm clipping at one, validation every 25 updates in the extension and a test when the budget ends. The event time is the second consecutive validation with at least 90% accuracy. The empirical RMST is the mean time truncated at the common budget, with events beyond it administratively censored. An event exactly at the budget is distinguished from censoring. Percentile intervals resample whole seeds and keep the pairing. Cells at a tuned rate estimate the result **conditional** on the grid choices, and the interval leaves out tuning uncertainty. The extra controls were designed with the pilot in view. The intervals are descriptive and not corrected for multiplicity. Times for the 80% and 95% thresholds are in the auditable summary.

## 5. Results

<!-- BEGIN VERIFIED NUMBERS -->

Two indexes checked on 3 December 2026 give 129,705 citations in OpenAlex and 302,129 in Google Scholar. Both counts are for the whole paper and the indexes have different coverage. Semantic Scholar rate-limited our queries, so its count is left out. [OpenAlex](results/final/openalex_verified.json) · [Google Scholar](results/final/scholar_verified.json).

The pilot has 16 tuning runs, 540 grid runs, 80 architecture-sensitivity runs and 20 rate runs. The final study has 408 tuning runs, 340 at the selected rate, 200 at the reference rate, 180 on the fresh grid and 480 positional and depth runs, plus 170 mechanism runs. We used 3 tuning seeds per rate and 10 evaluation seeds per cell.

### Time until two consecutive checks at 90%

| Comparison (restricted mean steps) | Adam, Δ [CI] | SGD, Δ [CI] |
|---|---:|---:|
| Attention, add distractors, rate tuned per cell | 45.0 [−56.3, 113.8] | 311.2 [263.7, 381.3] |
| Attention, length effect at d=4, rate tuned per cell | 102.5 [77.5, 135.0] | 297.5 [250.0, 362.5] |
| Attention, length effect at d=24, rate tuned per cell | −12.5 [−205.0, 110.0] | 325.0 [272.5, 405.0] |
| Attention, increase distance, rate tuned per cell | 50.0 [−18.8, 156.3] | 11.2 [−6.3, 28.8] |
| Attention, add distractors, fixed rate | 96.2 [80.0, 117.5] | 405.0 [333.7, 498.8] |
| Attention, add distractors, fresh grid | 87.5 [72.5, 103.4] | 399.2 [331.6, 485.0] |
| Attention, increase distance, fresh grid | −3.3 [−15.0, 6.7] | 1.7 [−10.0, 15.9] |
| Standard LSTM, add distractors | −1.2 [−3.8, 0.0] | 0.0 [0.0, 0.0] |
| Standard LSTM, increase distance | 916.2 [905.0, 925.0] | 897.5 [890.0, 905.0] |
| Chrono minus standard, long distance | −843.8 [−862.5, −823.7] | −766.2 [−787.5, −745.0] |
| Chrono minus standard, long distance, fixed rate | −843.8 [−862.5, −823.7] | −511.2 [−566.3, −460.0] |
| Log scale minus baseline, long, fixed rate | 63.8 [2.5, 156.3] | −113.8 [−131.3, −97.5] |
| Log scale forward only, fixed rate | 50.0 [12.5, 92.5] | −42.5 [−60.0, −22.5] |
| Log scale in the logit derivative only, fixed rate | −7.5 [−18.8, 1.3] | −77.5 [−102.5, −56.2] |
| Log scale minus baseline, long, tuned rates | 63.8 [2.5, 156.3] | −22.5 [−48.8, 3.8] |
| Boost marker gradient, long context | −2.5 [−7.5, 0.0] | −25.0 [−33.8, −16.2] |
| Shrink marker gradient, short context | 0.0 [0.0, 0.0] | −1.2 [−3.8, 0.0] |
| Associative recall, add distractors | 25.0 [25.0, 25.0] | 137.5 [127.5, 147.5] |
| Associative recall, log scale, long | −2.5 [−7.5, 0.0] | −25.0 [−50.0, 0.0] |
| Associative recall, log scale, long, common rate | −2.5 [−7.5, 0.0] | −42.5 [−50.0, −35.0] |

95% percentile intervals from resampling paired seeds. Where relevant, comparisons average over distances or lengths within each seed. The budget is 1,000 steps in the marker task and 1,400 in associative recall.

| Tuned rate | Adam, events / total | SGD, events / total |
|---|---:|---:|
| Attention baseline | 39/40 | 40/40 |
| Standard LSTM, short distance | 20/20 | 20/20 |
| Standard LSTM, long distance | 0/20 | 0/20 |
| Chrono, long distance | 20/20 | 20/20 |
| Recall baseline, short | 10/10 | 10/10 |
| Recall baseline, long | 10/10 | 10/10 |
| Recall with log scale, long | 10/10 | 10/10 |

With SGD at a fixed rate, the mean marker rescue equals **6.2%** of the length contrast. Per-seed ratios range from 0.0% to 13.8%.

The paired median of the tuned length contrast with Adam is 100.0 steps. The intervals and per-distance means keep the censored run.

| Threshold sensitivity, tuned rate | Adam, Δ at 80% / 95% | SGD, Δ at 80% / 95% |
|---|---:|---:|
| Attention, length | 93.8 / 45.0 | 306.2 / 311.2 |
| Standard LSTM, distance | 920.0 / 916.2 | 900.0 / 896.2 |

### Position and depth at a fixed rate

| Variant | Δ distance at n=128, SGD [CI] | Δ length, Adam / SGD | Test at new distance / without marker, Adam |
|---|---:|---:|---:|
| No positions | 5.0 [−20.0, 35.0] | 87.5 / 399.2 | 100.0% / 12.7% |
| Learned absolute | −42.5 [−97.5, 12.5] | 71.2 / 348.8 | 59.6% / 46.5% |
| Sinusoidal | 160.0 [45.0, 275.0] | 100.0 / 420.0 | 75.3% / 21.2% |
| RoPE | 17.5 [−47.5, 82.5] | 25.0 / 255.0 | 42.5% / 16.3% |
| ALiBi | 217.5 [177.5, 262.5] | 23.8 / 93.8 | 98.4% / 13.5% |
| Two causal layers | −15.0 [−37.5, 7.5] | 73.8 / 360.0 | 99.9% / 13.4% |
| Two global layers | −10.0 [−32.5, 10.0] | 71.2 / 365.0 | 100.0% / 13.1% |

### Size of the gradient and of the update

At short distance, the long/short ratio of mean norms is **0.256** for the marker gradient, 1.080 for the gradient of the shared K projection, 0.256 for the marker update with SGD and 0.999 with Adam. The long/short ratio of the per-example signal-to-spread diagnostic for the marker is 1.002. Boosting the marker in the long context multiplies the norm of its first update by 3.909 with SGD and by 1.001 with Adam.

In the pilot LSTM, the norm ratio at n=32 between d=24 and d=4 was 0.000185. The control that changes only the forget bias multiplied the initial norm at long distance by 4625.6.

Steps of the deterministic control with a single trainable margin and a target mass of 1/2.

| N | SGD | Adam |
|---:|---:|---:|
| 16 | 103 | 11 |
| 32 | 176 | 14 |
| 64 | 313 | 17 |
| 128 | 578 | 19 |
| 256 | 1099 | 22 |
| 512 | 2131 | 24 |

<!-- END VERIFIED NUMBERS -->

- **Fig. 1. Length, distance and censoring.** Fraction of seeds that have not yet confirmed the threshold, at the rates chosen per cell. Plus signs mark administrative censoring. Dotted lines are chrono at the long distance. [Vector figure](results/final/fig1_learning.pdf).
- **Fig. 2. Marker and temperature interventions.** The first panel shows per-seed ratios and their mean. The second shows per-seed step differences and means with paired CIs. A negative value means the intervention sped up confirmation. [Vector figure](results/final/fig2_interventions.pdf).
- **Fig. 3. Scalar control and positional generalisation.** Left, margin dynamics with frozen values. Right, final test with Adam at a fixed rate. Each point is a cell mean and the vertical bar summarises the cells of each variant. The dotted reference is the accuracy of the uniform predictor. [Vector figure](results/final/fig3_controls.pdf).

[Full numerical summary](results/final/summary.json).

## 6. Interpretation and limits

The cost of adding distractors is clear at a fixed rate, and with SGD after per-cell tuning. With Adam, the tuned-rate result depends on the distance and on the grid selection. The censored run in the short context raises its restricted mean and weakens the pooled contrast. The symmetry of the base system predicts equality **in distribution** across distances at a common rate. Choosing different rates with few seeds can break that equality in the empirical procedure. Keeping both the fixed-rate and the tuned results in the text shows this sensitivity.

The forget contrast is stronger within the LSTM than as a comparison between two architectures. An LSTM whose memory is tuned to the scale of interest learns the long distance with the same graph, and its advantage over the standard LSTM persists at a common rate. Chrono biases the model towards the time scales of the task. Opening the gates also changes state content, saturation and writing. The direct product and the bias control allow a partial mechanistic reading.

The marker results support a bounded causal conclusion. In those paired runs the treatment changes only the update of one parameter. With SGD it makes up much of the first-step norm deficit and explains a small fraction of the observable delay under this intervention. Shrinking the marker in the short context does not recreate the long-context problem either. Gradients of shared projections, the target's margin over wrong keys, value credit, clipping and the update history may all matter. The rescued fraction is a ratio of two restricted-time contrasts and depends on the chosen treatment. Mediation along a natural trajectory remains open.

With SGD, the full logarithmic scale reduces the time at a fixed rate, with a smaller effect when each variant is tuned. The control that changes only the multiplier into Q/K gives a bigger rescue than sharpening only the forward pass at the fixed rate. With Adam, the full logarithmic scale slows the marker task, and the Q/K-only branch has an interval that includes zero. The temperature changes selection and derivatives at the same time. The crossed interventions separate the explicit Q/K multiplier from the change in the softmax distribution. The forward-only branch keeps the effects of the attention distribution on V, on the logit gradient and on the loss. The larger cost with more keys in associative recall gives validity in a second kind of retrieval. The effect of rescaling in that task has to be compared at an equal rate, because independent tuning can pick different rates.

ALiBi makes a distance cost visible even with a direct edge. The rates are common and the transfer test shows whether a better within-distance time comes with worse generalisation. Two causal layers can use prefixes, while two global layers keep the symmetry. Architecture and parameter count are controlled between the two masks. The causal versus global contrast still changes which neighbours each position attends to.

**What would still lower the mark:** claiming that Adam removes the length difference or explains it on its own, extrapolating the scalar law to deep networks, adding the two temperature controls as if their effects were linear, treating censoring as permanent failure, or comparing families on efficiency using steps alone. The results are limited to random initialisation, short sequences and vocabularies, small projections and two controlled tasks. The budget matches updates and sequences per batch, but tokens and FLOPs per update differ. Some cells' rates sit at the edge of the grid, so the comparison supports sensitivity within a predefined set of rates. Intervals where every run is censored, or every observed time is identical, can be narrow even though the true tail is unknown. Training the LSTM on associative recall and a comparison with SSMs are outside the executed design.

## 7. Conservative assessment and LNCS plan

| Criterion | Indicative mark | What could cost marks |
|---|---:|---|
| Authority and reception | 14/15 | The count is for the paper as a whole, and the textbook quotes come from specific editions. |
| Deep learning specificity | 10/10 | The causal chain uses Q/K/V, softmax, residuals, BPTT, gates and Adam. |
| Depth of reasoning and evidence | 24–26/30 | The mediation is local to one parametrisation and associative recall simplifies the token format. |
| Rigour and critical evaluation | 16–18/20 | Few tuning seeds, a discrete grid, censoring, and controls designed after seeing the pilot. |
| Insight and surprise | 6–8/10 | The partial-rescue pattern and the forward/backward split are our own. The dilution explanation has close precedents. |
| Report quality | 12–13/15 | The notes and figures are ready. The LNCS manuscript still needs writing, layout and review. |
| **Total** | **≈80–85/100** | Indicative judgement of the topic and the available evidence. |

**Four main pages**

1. **P. 1. Claim, reception and question.** Vaswani's quote and Table 1 in one paragraph. Contrast D2L, Bishop and Hahn, and define path, \(n\), \(d\) and time to threshold.
2. **P. 2. Derivation and predictions.** The per-occurrence Jacobian, the forget product and the scalar prediction in a short box. The two-layer extension and the Adam details go to the supporting material.
3. **P. 3. Design and main result.** Coupling, separate seeds and censoring. Refer to Fig. 1 and Table 1, keeping the tuned and fixed-rate figures to four central rows.
4. **P. 4. Mechanism, scope and decision.** Fig. 2 for the size of the intervention, then chrono and associative recall. Close with a limit on extrapolation and an explicit one-sentence refinement.

**Four supporting pages.** Page A1 for Fig. 1 with confirmation curves and the censoring legend. A2 for Figs. 2 and 3, with the positional test as a secondary panel. A3 for the contrast table, rates, events and a summary of conditions. A4 for references, keeping those closest to the argument. The full grid and the literature map stay available with the code.

| Person | Deliverable |
|---|---|
| 1. Claim and reception | Text and bibliography, with anchors for the four textbook editions and an OpenAlex update before submission. |
| 2. Theory | Check the Jacobians, the causal bound and the scalar model by hand, and keep each assumption next to its formula. |
| 3. Transformer experiments | Audit the generator and the transfer test, explain the two masks, and summarise associative recall and the limits of temperature. |
| 4. LSTM and optimisers | Review the chrono scale, the bias control, the two-way intervention and the difference between update and gradient. |
| 5. Statistics, figures and editing | Check numbers from the JSON files, review censoring, edit and check the LNCS pages physically. |

## 8. Reproduction

From this folder, with any Python that has PyTorch, NumPy, SciPy and Matplotlib. The commands keep valid results and only compute missing configurations. The extra phases share the evaluation seeds of the final study. The positional extension and its base grid reuse the pilot generator with fresh seeds and the same rate across variants, so their comparison block has its own data streams.

~~~sh
python final_experiment.py all --jobs 10
python extensions.py grid --jobs 4
python extensions.py position --jobs 4
python final_theory.py
python verify_all.py --replay
python plot_final.py
~~~

[Verification output](results/final/verification.log) · [Selected rates](results/final/selected_rates.json) · [float64 controls](results/final/theory.json). The verifier recomputes the times from each curve, rebuilds the rate selection, requires exact coverage of the final stages, recomputes the float64 tests and compares the number blocks of both reports. The marks are an editorial judgement and the citation counts come from dated snapshots.
