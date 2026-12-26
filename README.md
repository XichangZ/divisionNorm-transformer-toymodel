# My first exploration

This is an exploration that very likely has no real-world practical value. After learning the nanoGPT taught by Karpathy, I tried to understand the functions of Norms in my mindset. In this period, I found a kind of Norm in biology. I learned about it, and I found that this Norm is really fit to my mindset—each design should have some meanings in philosophy. After multiple updates and iterations, today I organized all of my findings and learning process into a new README.
The codes for 157M model experiment is in(https://github.com/XichangZ/post-train-learning)

## Conclusion

When applying GELU in the hidden layers and DN after projecting back to `n_embd`, the BPC (Bits Per Character) is slightly lower than that of a conventional FFN (by approximately 0.02), while the computational speed drops slightly. Applying DN concurrently across both the T (sequence) and C (channel) dimensions in the hidden layers can largely replace non-linear activations (ReLU/GELU). However, this comes at the cost of reduced computational speed. Subsequently, this conclusion was also validated on a ~167M-parameter model.

**Update (2026-12-06):** Today, we refactored our experiments and found that operations along the $C$ dimension have minimal impact on the final validation loss once GELU is already present. After initial discussion and debate with AI, I concluded that the effectiveness of combining Divisive Normalization (DN) with the FFN stems primarily from causal convolution along the $T$ dimension—an insight that has deepened my understanding of the Transformer architecture, which I detail in Section 3. However, does this mean operations along the $C$ dimension are completely useless? I noticed that low-rank factorization along the $C$ dimension actually serves a role functionally similar to nonlinear activation functions. Subsequent SVD and ablation experiments supported this intuition, and there is good reason to believe its benefits will become more pronounced when trained on larger corpora.

**Update (2026-12-14):** In the ~167M-parameter (`1.86B`-token) experiments, this intuition was corroborated: `pure_DN` eliminated small-corpus overfitting and outperformed GELU by a small but consistent margin across multiple benchmarks. However, it has not yet been compared against `SwiGLU`, which shares a closely related design philosophy.

## Limitation

Given that the excessive memory usage and slow backpropagation of the DN part have not yet been addressed, this conclusion is clearly meaningless for the real-world industry. I will try my best to address this in the future.

**Update (2026-12-06):** In fact, I found today that the DN layer itself does not introduce excessive VRAM overhead (+354 MB at the FFN output), and there is still room for further optimization through kernel fusion. Today, I also learned about FlashAttention (`F.scaled_dot_product_attention`) and `bfloat16` mixed-precision training, and rewrote the underlying model code using both techniques. This drastically accelerated training speed (2.82× faster and 56% less peak VRAM), enabling me to run far more experimental iterations within a limited timeframe.

**Update (2026-12-14):** Even with operator fusion (`torch.compile`) on Colab, the computational overhead brought by the convolution layer remains unavoidable (`1.73–1.78×` slower on L4). That said, weight-spectrum inspection suggests the convolution kernel size can actually be reduced to `4`, which may slightly improve computational efficiency.

## 0. Talk about LN

What does LN do? In my opinion, LN aggregates all information across the feature (channel) dimension, which introduces a certain degree of noise to some extent, thereby enhancing the model's attention mechanism and generalization capability. But, the network can't decide which features to be aggregated, that's why I was hooked by DN for almost a month.

## 1 the formula in biology

$$y_i=\frac{z_i}{\beta_i+\sum_j \gamma_{ij}\,|z_j|^{\alpha}}$$

## 2 the formula I use

$$h=\big(x-\overline{x}_{C}\big)^{\!\top},\qquad e_j=|h_j|^{p},\qquad D=\beta+\Gamma e$$

$$\Gamma e=k\odot e+U\left(V^{\top}e\right),\qquad \gamma_{ij}=\sum_{q=1}^{r}u_{iq}\,v_{jq}$$

$$g_i=\frac{D_i}{D_i^{2}+1},\qquad y_i=h_i\,g_i$$

*(Note: in the ~167M `pure_DN` scale-up in Section 4.2, channel mean subtraction is omitted so that $h = x^{\top}$, with $p = 2$, $\varepsilon = 1.0$, causal depthwise temporal convolution $k$, and low-rank channel coupling $UV^{\top}$.)*

## 3 Why do I think it useful

After reading my thoughts on LN, you might notice that I actually prefer doing this DN in the feature (Channel) dimension. But funny enough, as a beginner, I messed up using PyTorch's `nn.Conv1d` at the very beginning, which made me apply DN to the temporal (T) dimension first. Surprisingly, this gave a small but real improvement, and that's why the formula for calculating D includes a term for the T dimension.

Later, to fix this "mistake", I started adding C-dimension processing. But I quickly realized that using the exact same method isn't necessarily optimal because the C dimension is just too large. Thinking back to the CR (Column-Row) decomposition I learned in linear algebra, I figured: not all feature dimensions are equally critical. Especially in hidden layers, column vectors are very likely to be linearly correlated. So, I used CR decomposition to handle this. This lets the model decide by itself which vectors should be correlated and which columns are more important, without dragging a massive C×C matrix into backpropagation. That's the whole story behind the C dimension processing.

As for the smoothing part, that idea actually came from an AI. But I didn't listen to its advice to set epsilon very small. Instead, I made it look like an activation function, using initialization to keep the input D within `[−1, 1]`. The AI also suggested initializing D near 1, but I don't think that's a good idea. It would trap the network in a local optimum right at the extreme point of D=1 too early, making the learnable parameters pretty much useless. The trade-off is giving up the regions outside `[−1, 1]`, since most D values won't go there anyway—they'll just get stuck in local optima at the boundaries.

Update: After adding the operation on the C dimension, I forgot about the change to D's initial value, which caused D to get stuck at a point where the gradient is zero. I have now fixed this. Furthermore, after completing the ~167M-parameter experiment, I found that a better choice is to initialize `beta` to a positive value for channels whose convolution kernels are initialized negative (`w[::2] < 0`), which reduces dead neurons in shallow layers.

**Update (2026-12-06):** In a standard Transformer, self-attention mixes information along the $T$ (sequence) dimension, while the FFN only performs token-wise nonlinear transformations along the $C$ (channel) dimension, creating a natural separation. Integrating DN into the FFN breaks this isolation by giving the FFN a local receptive field along the temporal ($T$) dimension, thereby strengthening the network's representational capacity. As for operations along the $C$ dimension, SVD inspection revealed that when GELU is present they behave more like standard normalization—the network autonomously collapses $UV^\top$ into an operation that functions almost exclusively like a rank-1 matrix (global RMS energy pooling). I attribute this to the fact that the intended nonlinear functionality along the $C$ dimension is already fulfilled by GELU. Consequently, I replaced the GELU activation inside the FFN with DN (`Linear → DN → Linear`) and observed faster fitting, stronger early-stage validation loss (through step 2,500), and lower training loss, albeit with heavier overfitting on this small corpus—a phenomenon I expect can be mitigated by scaling up the training corpus. Later, in the 2026-12-14 ~167M experiments, this intuition was verified: the overfitting issue was resolved, and benchmark performance improved slightly.

## 4 Experiments

### 4.1 Early Small-Scale Experiments (13M, Shakespeare)

All runs below are trained for 7,001 steps on the Shakespeare corpus (1.8M tokens, 3,000-token BPE) with 3 paired seeds (`547338`, `547457`, `479337`), isolated RNG streams for init / train / fixed 50-batch eval, fused QKV + `F.scaled_dot_product_attention`, `bfloat16` mixed precision, and `AdamW(fused=True)` on an RTX 5060 Laptop (8 GB).

#### Parameter-matched 4-arm ablation (3 seeds, paired)

| Arm (`--exp`) | FFN structure | Effective params | Final val (@7000) | Best val | Paired Δ vs. base (final, 95% CI) | Δ BPC | Train (@7000) | Speed (ms/step) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `Linear → GELU → Linear` (`H=1560`) | 13,154,376 | 3.9529 ± 0.0223 | 3.9526 ± 0.0223 | — | — | 2.9057 | ~89.5 | 2.20 GB |
| **`dn_r0`** | `GELU FFN + DN(384, r=0)` (`H=1536`) | **13,082,808** | **3.9089 ± 0.0175** | **3.9062 ± 0.0179** | **−0.0440 ± 0.0154** | **−0.0205** | 2.6778 | ~117.4 | 2.55 GB |
| `dn_r1` | `GELU FFN + DN(384, r=1)` (`H=1536`) | 13,087,416 | 3.9115 ± 0.0179 | 3.9110 ± 0.0182 | −0.0414 ± 0.0531 | −0.0193 | 2.6816 | ~118.5 | 2.55 GB |
| `pure_dn` | `Linear → DN(1464, r=16) → Linear` (no GELU) | 13,141,848 | 4.0120 ± 0.0323 | 3.9965 ± 0.0284 | +0.0591 ± 0.0499 | +0.0275 | **2.6043** | ~215.2 | 3.25 GB |

*(Single-seed reference on seed `547338`: `dn_r16` achieves final val `3.9004` / best `3.8991`, nearly identical to `dn_r0` `3.9045` and `dn_r1` `3.8928`.)*

![Paired comparison](figures/fig_paired_diff.png)

Per-seed paired differences vs. `base` (final @7000):
- **`dn_r0` (T-only causal DN)**: `−0.0479 / −0.0369 / −0.0473` (3/3 win, σ = 0.0062). Using **72k fewer parameters** than `base`, temporal causal DN alone accounts for the entire reliable gain.
- **`dn_r1` (T + Rank-1 C-coupling)**: `−0.0596 / −0.0179 / −0.0468` (3/3 win, σ = 0.0214). Adding Rank-1 C-coupling does not significantly improve mean val over `dn_r0` (`+0.0026 ± 0.0384`) and adds seed variance, though it consistently halves temporal kernel sign flips.
- **`pure_dn` (replacing GELU completely)**: `+0.0362 / +0.0677 / +0.0735`. Notably, `pure_dn` **leads `base` across all 3 seeds for the first 2,500 steps** (by `0.05–0.14` nats) and reaches the **lowest training loss (`2.604`)**, showing strong nonlinear capacity without any GELU/ReLU—but overfits earlier once the small 1.8M-token corpus repeats.

![Validation loss](figures/fig_val_curves.png)

#### Operating point, β trajectories, and T/C interaction

With `β = −1.0`, the operating point sits on the peak of `g(D) = D / (D² + 1)` where `dg/dD = 0`, so `β` barely moves (`Δβ ≈ 0.03` over 5,000 steps). Initializing at `β = −0.5` moves the layer to a region with slope `0.48`; across all 3 seeds, `β` converges smoothly to `≈ −0.68` (`FFN + DN`, slope `0.25`) or `≈ −0.55` (`Pure DN`, slope `0.41`).

Meanwhile, the right panel shows a clean division of labor between the T and C axes: without C-coupling (`dn_r0`), **13.5%** of temporal kernels flip sign during training; adding just a single channel rank (`dn_r1`) cuts kernel flips in half to **6.4%**, and full `r=16` (`pure_dn`) keeps flips at **2.9%**.

![Gain curve](figures/fig_gain_curve.png)
![β and kernel flip trajectories](figures/fig_beta.png)

#### SVD spectral evidence: Rank-1 collapse vs. nonlinear takeover

Decomposing the learned low-rank coupling matrix `W = UVᵀ` reveals a sharp functional contrast depending on whether GELU is present:
- **With GELU (`dim=384`)**: `W = UVᵀ` collapses almost to **Rank-1** (`79%–97%` of spectral energy in the top singular value across layers). Its top singular vector `v₁` aligns strongly with the all-ones vector (`cos(v₁, 1) = +0.43 ~ +0.75`), meaning the network effectively rediscovers global channel-wise RMS energy pooling.
- **Without GELU (`Pure DN, dim=1464`)**: Removing GELU forces `UVᵀ` to take over cross-channel nonlinear interaction—effective rank jumps to **`10.5–12.4 / 16`** across all 6 layers.

![SVD rank spectrum](figures/fig_svd_rank.png)

#### Fit vs. generalization & Limitations

DN increases effective model capacity: all DN variants push training loss substantially lower than `base`, widening the train/val gap (`1.05 → 1.23 → 1.41`). Main limitations: single small dataset (Shakespeare, 1.8M tokens), 13M parameter scale, and `pure_dn` incurs a ~2.4× step-time overhead without custom fused GPU kernels. Testing `pure_dn` in a large-corpus, non-repeating regime (where higher capacity does not turn into memorization) led directly to the ~167M follow-up in Section 4.2.

![Fit vs generalization](figures/fig_gap.png)

#### Engineering speedup & reproduction

Refactoring the naive 8-head Python loop + FP32 training to fused QKV + `F.scaled_dot_product_attention` + `bfloat16` autocast + `AdamW(fused=True)` cut training time by **2.8×** and peak VRAM by **56%** on RTX 5060 (8 GB):

| Optimization step (with DN) | Speed (ms/step) | Peak VRAM |
|---|---:|---:|
| Baseline (8-head loop + FP32) | 309.6 | 5,901 MB |
| + Fused QKV & SDPA (FP32) | 244.7 | 4,150 MB |
| + `bfloat16` mixed precision | 124.1 | 2,825 MB |
| + Fix `β` fp32 upcast & `fused AdamW` | **109.9** *(train-only)* | **2,612 MB** |

![GPU speed and VRAM](figures/fig_perf.png)

To reproduce any arm and regenerate figures:
```bash
python DNtrain.py --seed 547338 --exp dn_r0 --append-log data/datas.txt
python make_figs.py en
```

---

### 4.2 Scaling Up to ~167M Parameters (1.86B Tokens, 2026-12-14)

To directly test the small-corpus hypothesis—whether `pure_DN` (completely replacing GELU, zero GELU/ReLU anywhere in the network) stops overfitting and remains competitive on a non-repeating corpus—we trained a strictly parameter-matched pair of 18-layer models (`n_embd=768`, `num_heads=12`, `block_size=512`, GPT-2 `r50k` vocab `50,257`, tied embeddings, `dropout=0.0`) on **`tinybrain-pretrain-corpus-2b`** (`1.859B` training tokens, `18.79M` document-level zero-leakage validation tokens, `4.158 bytes/token`) for `28,400` steps (`65,536 tok/step`, `1.86B` tokens total, cosine LR `5e-4 → 5e-5`, warmup `500`, `wd=0.1`, `BF16`, single seed `1337`):

- **`GELU` Baseline (`166.53M` params)**: `H = 3072`, forward FLOPs `360.31 MFLOPs/tok`.
- **`pure_DN` Plan C (`166.39M` params, `−0.08%`)**: `H = 2816`, `k = 8`, `r = 64`, `beta_init = −0.5`, no channel mean subtraction (`h = xᵀ`), forward FLOPs `359.94 MFLOPs/tok` (`−0.10%` theoretical FLOPs).

Data-stream synchronization was verified across all `28,400` steps (`corr(Δloss_G, Δloss_DN) ≥ +0.998` even after `pure_DN` resumed from L4 `16×8` onto A100 `32×4` at step `17,000`). Both evaluated checkpoints are step-matched at `step 28,000`.

#### Main Evaluation Results (`T = 512`, `BF16`, Single Seed `1337`)

| Benchmark | Metric | Official GPT-2 Small *(anchor: `124.4M`, ~10–40B tok)* | `GELU` Baseline (`166.53M`, `1.86B` tok) | `pure_DN` (`166.39M`, `1.86B` tok) | `pure_DN − GELU` & Statistical Check |
|---|---|---:|---:|---:|---|
| **`val.bin` (1,024 disjoint blocks, 524K tok)** | Loss / PPL / BPB | `3.1763` / `23.96` / `1.102` | `2.6150` / `13.67` / `0.9073` | **`2.5951`** / **`13.40`** / **`0.9004`** | **`−0.0199 ± 0.0012`** ($t=-17.16$, `719/1024` blocks, `8/8` corpus bands) |
| **WikiText-103 test (61 independent articles)** | Token-weighted PPL | **`36.32`** *(553-block)* | `46.38` *(553-block: `46.87`)* | **`43.55`** *(553-block: `44.10`)* | Article diff **`−0.0681 ± 0.0036`** ($t=-18.82$, `61/61` articles)* |
| **LAMBADA OpenAI (5,153 items, fiction)** | Acc / Word PPL | **`30.89%`** / `39.10` | `22.65%` / `164.51` | **`24.74%`** / **`129.02`** | **`+2.09%`** (McNemar $p=5.0\times 10^{-5}$), NLL $p=2.7\times 10^{-29}$ |
| **HellaSwag val (1,000 items)** | `acc_norm` (`acc`) | `35.60%` (`33.0%`) | `36.10%` (`32.3%`) | `37.90%` (`32.7%`) | `+1.80%` ($p=0.142$, **n.s.**) / `+0.40%` ($p=0.643$, **n.s.**) |
| **ARC-Easy test (2,376 items)** | `acc` / `acc_norm` | `43.77%` / `39.39%` | `47.10%` / `41.08%` | `47.77%` / `42.89%` | `+0.67%` ($p=0.487$, **n.s.**) / `+1.81%` ($p=0.0206$, borderline) |

*\*Notes: (1) Official GPT-2 Small is an external capability anchor only—not a controlled baseline—due to differing parameter counts, depth, and pretraining corpora. (2) `tinybrain-pretrain-corpus-2b` contains ~25.7% Wikipedia-derived text, so WikiText-103 is not verified as strictly uncontaminated OOD, though both `GELU` and `pure_DN` saw the exact same training data; LAMBADA (fiction) is the cleanest OOD signal. (3) The random 50-batch log-best at step 28,000 (`2.5508` vs. `2.5311`, diff `−0.0197`) carries `~0.064 nats` of selection bias relative to the unbiased disjoint 1,024-block average above. (4) `BF16` vs. `FP32` drift is negligible (`+0.00011` for `pure_DN`, `+0.00036` for `GELU`). (5) On `val.bin`, next-token Top-1 accuracy rises modestly (`39.56% → 39.66%`) while output entropy drops (`3.345 → 3.310`), indicating the gain comes mainly from better probability calibration.*

![GELU vs pure_DN paired training curves and generalization gap](figures/fig_167m_curves.png)

![Benchmark comparison: Official GPT-2 Small vs GELU vs pure_DN](figures/fig_167m_benchmark.png)

#### Key Findings & Mechanistic Diagnostics at ~167M

1. **Small-corpus overfitting completely disappeared**: Across all 57 paired eval checkpoints (`step ≥ 500`), `pure_DN` won `57/57` evals (`1,393/1,396` training batches), with mean generalization gap (`Val − Train`) matching `GELU` (`+0.0239` vs. `+0.0246 nats`). Its paired advantage narrowed to `−0.009 nats` mid-training and widened back to `−0.0184 ± 0.0014 nats` during late cosine annealing (`24k–28.4k`).
2. **Dynamic bidirectional gating & push-pull opposition**: Probing `g = D / (D² + 1)` on validation data shows the gate is genuinely input-dependent: `83%–95%` of channels dynamically cross zero across tokens, and `90%–99%` of activations stay inside the non-saturated `|D| < 1` regime. Because `e = h²` is even in `h`, `y = h · g` is strictly odd in `h`, allowing each hidden neuron to flip write polarity dynamically. In middle-to-deep layers (`L4–L14`), the low-rank term and temporal convolution term are negatively correlated (`r = −0.27` to `−0.39`), operating in push-pull opposition. Depth-wise, `median(|g|)` (`0.125 → 0.369`) and `RMS(h)` (`0.509 → 0.956`) **co-grow** together to match Pre-LN residual-stream growth (`RMS(x_in): 0.77 → 3.45`), rather than inversely compensating each other.
3. **The "106 Dead Even Channels" Discovery (Double-Negative Initialization Trap)**: Initial SVD inspection appeared to show rank-1 collapse in `L1–L3` (`PR = 1.45 / 2.66 / 11.92`) and an anomalous `6.1×` low-rank amplitude ratio in `L1`. Channel-level probing overturned that interpretation: **106 channels across `L1–L3` (`69` in `L1`, `25` in `L2`, `12` in `L3`)—106 out of 106 even-indexed ($p \approx 2^{-106}$)**—crossed the `D = −1` stationary cliff (`dg/dD` sign flip) because even channels were doubly negative at initialization (`w[::2] = −0.3/k`, `beta_init = −0.5`). Once past `D < −1`, gradient descent pushed them to `D ≈ −18`, `|g| ≈ 0.055`, `c_proj` col-norm `0.16` (zeroing all 106 changes val loss by `−0.00009 nats`). Excluding those `2.45%` dead channels immediately restores `L1` to **`PR = 37.76`** (from `1.45`), `s₁ = 2.86` (from `21.55`), and `|lr|/|conv| = 3.00×` (from `6.1×`). Across all 18 layers of alive channels, **effective rank stays high (`PR ≈ 32–44 / 64`) and channel-term amplitude exceeds temporal conv by `2.5–3.5×`**, while the temporal kernel exhibits a `lag 1` peak (`mean(|w|) = 0.173`) only in shallow layers (`L0–L5`) and decays to `≤ 0.019` at `lag 4–7`. This directly motivates symmetric initialization (`beta_init = +0.5` for negative-init conv channels) and smaller kernels (`k = 4`).
4. **Mean-Preserving Inference-Time Ablations**: On 64 disjoint validation blocks (`intact = 3.4430`), replacing each branch with its per-channel constant mean (removing static DC offset bias that inflated naive zeroing) yields nearly equal co-adapted dynamic reliance on temporal conv (`mean_conv: +3.23 nats`; `mean_lag1..7: +2.44`) and low-rank channel coupling (`mean_lr: +3.29`; naive `V = 0` `+4.58` included `+1.30` of DC shift). Blocking dynamic sign-crossing (`no_sign_flip`) alone costs `+2.69 nats`. *(Caveat: inference-time ablations measure reliance of an already co-adapted network, not from-scratch training impact.)*
5. **Short-Context Cold-Start Vulnerability**: Per-position evaluation on the 1,024 disjoint blocks shows `pure_DN` is *worse* than `GELU` at `t = 1` (`+0.0361 nats`) and `t = 2..3` (`+0.0068`) due to zero-padded `Conv1d(k=8)`, flipping ahead from `t ≥ 4` and reaching `−0.0218` at `t = 256..511`.

![18-layer pure_DN weight anatomy](figures/fig_167m_anatomy.png)

![524K fixed validation and zero-training causal ablations](figures/fig_167m_ablation.png)

#### Explicit Limitations & Open Questions at ~167M

- **Wall-Clock Speed vs. Theoretical FLOPs**: Despite `−0.10%` fewer theoretical FLOPs, unfused memory-bound operations make `pure_DN` **`1.73–1.78×` slower** in L4 training (`16.3–16.8K` vs. `29.0K tok/s`) and **`1.47×` slower** in local RTX 5060 `BF16` inference (`31.1K` vs. `45.8K tok/s`). Under an **iso-wall-clock** compute budget, `GELU` could train on ~75% more tokens and would likely surpass `pure_DN` without custom fused Triton/CUDA kernels.
- **Single Random Seed**: The 166M pair uses a single seed (`1337`); evaluation $t$-tests rule out sampling noise on the test sets, not cross-seed training variance.
- **Confounded Attribution & Missing Modern Baselines**: Relative to vanilla `GELU`, `pure_DN` simultaneously introduces multiplicative gating, `k = 8` causal temporal convolution, and low-rank signed divisive normalization. Determining how much of the gain comes specifically from the divisive normalization law requires from-scratch 166M comparisons against **`SwiGLU`**, **`pure_DN (k=1)`**, and **`GELU + Conv1d(k=8)`**, which remain future work.

## 5 thanks for my AI

Without AI, I wouldn't have had such a joyful time exploring. Most of the code in this repo inherits from my previous project, nanoGPT. The core DN code is handwritten by me, the code for tracking experimental data was written by my AI, and honestly, most of this README's translation was also produced by AI. Hehe, to tell the truth, the large-scale experiment report section was compiled by AI—it was getting way too late and I got a bit lazy, though every conclusion in it was thoroughly debated between me and two different AIs.

Just yesterday, there was an announcement claiming that AI had cracked the Riemann Hypothesis. It made me both excited and a bit sad. It's already hard to imagine what life would be like without AI. Without it, I couldn't have learned this fast, and my life wouldn't be this convenient.

I'll stop writing here. Maybe this repo is just a "garbage project" produced by me and AI, but the joy of free exploration is unforgettable: staring at the loss printing line by line, and sharing the thrill with a friend when the val loss dropped below 3.9 (on another seed).

Trivial, but deeply meaningful to me. The learning journey continues.
