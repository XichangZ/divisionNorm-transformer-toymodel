# My first exploration
After learning the nanoGPT taught by Karpathy,I tried to understand the functions of Norms in my mindset.In this period,I found a kind of Norm in biology.I learned about it,and I found that this Norm is really fit to my mindset--each design should have some meanings in philosophy.
## Conclusion
When mixing ReLU in the hidden layers with DN in the normal layers, the BPC (Bits Per Character) is slightly lower than that of a conventional FFN (by approximately 0.02), while the computational speed remains virtually unchanged.
Applying DN concurrently across both the T (sequence) and C (channel) dimensions in the hidden layers can completely replace non-linear activations (ReLU/GELU). However, this comes at the cost of reduced computational speed.

**Update (2026-12-06):** Today, we refactored our experiments and found that operations along the $C$ dimension have minimal impact on the final validation loss once GELU is already present. The effectiveness of combining Divisive Normalization (DN) with the FFN stems primarily from causal operations along the $T$ dimension—an insight that has deepened my understanding of the Transformer architecture, which I detail in Section 3. However, does this mean operations along the $C$ dimension are completely useless? I noticed that $C$-dimension coupling actually serves a role functionally similar to nonlinear activation functions. Subsequent SVD and ablation experiments supported this intuition, and there is good reason to believe its benefits will become more pronounced when trained on larger corpora.
## Limitation
Given that the excessive memory usage and slow backpropagation of the DN part have not yet been addressed, this conclusion is clearly meaningless for the real-world industry. I will try my best to address this in the future.


The main limitations come from two aspects:

1.We have not validated it on networks with more parameters, but it has already shown better performance on this network. I will add experiments for this part in the follow-up.

2.VRAM Constraints: The other limitation is GPU memory (VRAM). The current implementation of DN is extremely memory-intensive, which is the primary reason I couldn't push forward with more experiments.The memory overhead is primarily caused by the explicit computation of statistics across both the T and C dimensions, which prevents PyTorch from fusing the operations and creates large intermediate tensors.

Perhaps after learning more related knowledge in the future, I will return to improve this project. Although this finding is relatively trivial, it is my first research exploration project, and it has brought me immense joy and personal growth.

**Update (2026-12-06):** In fact, I found today that the DN layer itself does not introduce excessive VRAM overhead (+354 MB at the FFN output), and there is still room for further optimization through kernel fusion. Today, I also learned about FlashAttention (`F.scaled_dot_product_attention`) and `bfloat16` mixed-precision training, and rewrote the underlying model code using both techniques. This drastically accelerated training speed (2.82× faster and 56% less peak VRAM), enabling me to run far more experimental iterations within a limited timeframe.
## 0.Talk about LN
What does LN do?In my opinion,LN aggregates all information across the feature (channel) dimension, which introduces a certain degree of noise to some extent, thereby enhancing the model's attention mechanism and generalization capability.But, the network cann't decide which features to be aggregated,that's why I was hooked by DN for almost a month.  
## 1 the formula in biology

$$y_i=\frac{z_i}{\beta_i+\sum_j \gamma_{ij}\,|z_j|^{\alpha}}$$

## 2 the formula I use

$$h=\big(x-\overline{x}_{C}\big)^{\!\top},\qquad e_j=|h_j|^{p},\qquad D=\beta+\Gamma e$$

$$\Gamma e=k\odot e+U\left(V^{\top}e\right),\qquad \gamma_{ij}=\sum_{q=1}^{r}u_{iq}\,v_{jq}$$

$$g_i=\frac{D_i}{D_i^{2}+1},\qquad y_i=h_i\,g_i$$

## 3 Why do I think it useful

After reading my thoughts on LN, you might notice that I actually prefer doing this DN in the feature (Channel) dimension. But funny enough, as a beginner, I messed up using PyTorch's nn.Conv1d at the very beginning, which made me apply DN to the temporal (T) dimension first. Surprisingly, this gave a small but real improvement, and that's why the formula for calculating D includes a term for the T dimension.

Later, to fix this "mistake", I started adding C-dimension processing. But I quickly realized that using the exact same method isn't necessarily optimal because the C dimension is just too large. Thinking back to the CR (Column-Row) decomposition I learned in linear algebra, I figured: not all feature dimensions are equally critical. Especially in hidden layers, column vectors are very likely to be linearly correlated. So, I used CR decomposition to handle this. This lets the model decide by itself which vectors should be correlated and which columns are more important, without dragging a massive C×C matrix into backpropagation. That's the whole story behind the C dimension processing.

As for the smoothing part, that idea actually came from an AI. But I didn't listen to its advice to set epsilon very small. Instead, I made it look like an activation function, using pre-clamping to keep the input D within [−1,1]. The AI also suggested initializing D near 1, but I don't think that's a good idea. It would trap the network in a local optimum right at the extreme point of D=1 too early, making the learnable parameters pretty much useless. The trade-off is giving up the regions outside [−1,1], since most D values won't go there anyway—they'll just get stuck in local optima at the boundaries.

Update: After adding the operation on the C dimension, I forgot about the change to D’s initial value, which caused D to get stuck at a point where the gradient is zero. I have now fixed this.

So, regarding this smoothing part, there are actually quite a few experiments I haven't tried yet.

**Update (2026-12-06):** In a standard Transformer, self-attention mixes information along the $T$ (sequence) dimension, while the FFN only performs token-wise nonlinear transformations along the $C$ (channel) dimension, creating a natural separation. Integrating DN into the FFN breaks this isolation by giving the FFN a local receptive field along the temporal ($T$) dimension, thereby strengthening the network's representational capacity. As for operations along the $C$ dimension, SVD inspection revealed that when GELU is present they behave more like standard normalization—the network autonomously collapses $UV^\top$ into an operation that functions almost exclusively like a rank-1 matrix (global RMS energy pooling). I attribute this to the fact that the intended nonlinear functionality along the $C$ dimension is already fulfilled by GELU. Consequently, I replaced the GELU activation inside the FFN with DN (`Linear → DN → Linear`) and observed faster fitting, stronger early-stage validation loss (through step 2,500), and lower training loss, albeit with heavier overfitting on this small corpus—a phenomenon I expect can be mitigated by scaling up the training corpus.

## 4 Experiments

All runs below are trained for 7,001 steps on the Shakespeare corpus (1.8M tokens, 3,000-token BPE) with 3 paired seeds (`547338`, `547457`, `479337`), isolated RNG streams for init / train / fixed 50-batch eval, fused QKV + `F.scaled_dot_product_attention`, `bfloat16` mixed precision, and `AdamW(fused=True)` on an RTX 5060 Laptop (8 GB).

### Parameter-matched 4-arm ablation (3 seeds, paired)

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

### Operating point, β trajectories, and T/C interaction

With `β = −1.0`, the operating point sits on the peak of `g(D) = D / (D² + 1)` where `dg/dD = 0`, so `β` barely moves (`Δβ ≈ 0.03` over 5,000 steps). Initializing at `β = −0.5` moves the layer to a region with slope `0.48`; across all 3 seeds, `β` converges smoothly to `≈ −0.68` (`FFN + DN`, slope `0.25`) or `≈ −0.55` (`Pure DN`, slope `0.41`).

Meanwhile, the right panel shows a clean division of labor between the T and C axes: without C-coupling (`dn_r0`), **13.5%** of temporal kernels flip sign during training; adding just a single channel rank (`dn_r1`) cuts kernel flips in half to **6.4%**, and full `r=16` (`pure_dn`) keeps flips at **2.9%**.

![Gain curve](figures/fig_gain_curve.png)
![β and kernel flip trajectories](figures/fig_beta.png)

### SVD spectral evidence: Rank-1 collapse vs. nonlinear takeover

Decomposing the learned low-rank coupling matrix `W = UVᵀ` reveals a sharp functional contrast depending on whether GELU is present:
- **With GELU (`dim=384`)**: `W = UVᵀ` collapses almost to **Rank-1** (`79%–97%` of spectral energy in the top singular value across layers). Its top singular vector `v₁` aligns strongly with the all-ones vector (`cos(v₁, 1) = +0.43 ~ +0.75`), meaning the network effectively rediscovers global channel-wise RMS energy pooling.
- **Without GELU (`Pure DN, dim=1464`)**: Removing GELU forces `UVᵀ` to take over cross-channel nonlinear interaction—effective rank jumps to **`10.5–12.4 / 16`** across all 6 layers.

![SVD rank spectrum](figures/fig_svd_rank.png)

### Fit vs. generalization & Limitations

DN increases effective model capacity: all DN variants push training loss substantially lower than `base`, widening the train/val gap (`1.05 → 1.23 → 1.41`). Main limitations: single small dataset (Shakespeare, 1.8M tokens), 13M parameter scale, and `pure_dn` incurs a ~2.4× step-time overhead without custom fused GPU kernels. Testing `pure_dn` in a large-corpus, non-repeating regime (where higher capacity does not turn into memorization) remains future work.

![Fit vs generalization](figures/fig_gap.png)

### Engineering speedup & reproduction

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

## 5 thanks for my AI
Without AI, I wouldn't have had such a joyful time exploring. Most of the code in this repo inherits from my previous project, nanoGPT. The core DN code is handwritten by me, the code for tracking experimental data was written by my AI, and honestly, most of this README's translation was also produced by AI.

Just yesterday, there was an announcement claiming that AI had cracked the Riemann Hypothesis. It made me both excited and a bit sad. It's already hard to imagine what life would be like without AI. Without it, I couldn't have learned this fast, and my life wouldn't be this convenient.

I'll stop writing here. Maybe this repo is just a "garbage project" produced by me and AI, but the joy of free exploration is unforgettable: staring at the loss printing line by line, and sharing the thrill with a friend when the val loss dropped below 3.9 (on another seed).

Trivial, but deeply meaningful to me. The learning journey continues.

