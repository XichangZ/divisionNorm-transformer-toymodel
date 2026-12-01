# My first exploration
After learning the nanoGPT taught by Karpathy,I tried to understand the functions of Norms in my mindset.In this period,I found a kind of Norm in biology.I learned about it,and I found that this Norm is really fit to my mindset--each design should have some meanings in philosophy.
## Conclusion
When mixing ReLU in the hidden layers with DN in the normal layers, the BPC (Bits Per Character) is slightly lower than that of a conventional FFN (by approximately 0.02), while the computational speed remains virtually unchanged.
Applying DN concurrently across both the T (sequence) and C (channel) dimensions in the hidden layers can completely replace non-linear activations (ReLU/GELU). However, this comes at the cost of reduced computational speed.
## Limitation
Given that the excessive memory usage and slow backpropagation of the DN part have not yet been addressed, this conclusion is clearly meaningless for the real-world industry. I will try my best to address this in the future.


The main limitations come from two aspects:

1.We have not validated it on networks with more parameters, but it has already shown better performance on this network. I will add experiments for this part in the follow-up.

2.VRAM Constraints: The other limitation is GPU memory (VRAM). The current implementation of DN is extremely memory-intensive, which is the primary reason I couldn't push forward with more experiments.The memory overhead is primarily caused by the explicit computation of statistics across both the T and C dimensions, which prevents PyTorch from fusing the operations and creates large intermediate tensors.

Perhaps after learning more related knowledge in the future, I will return to improve this project. Although this finding is relatively trivial, it is my first research exploration project, and it has brought me immense joy and personal growth.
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

## 4 Experiments

### Parameter-matched comparison (3 seeds, paired)

| | best val | BPC | params |
|---|---|---|---|
| with DN (hidden 1536) | 3.904 ± 0.023 | 1.817 | 13,271,736 |
| GELU FFN (hidden 1585) | 3.955 ± 0.019 | 1.840 | 13,272,030 |
| **paired Δ** | **−0.051 ± 0.006** | **−0.024** | 0.002% |

![Paired comparison](figures/fig_paired_diff.png)

Per-seed differences: −0.045 / −0.054 / −0.053 (all same sign), 95% CI ±0.013.

![Validation loss](figures/fig_val_curves.png)

### Why the initialization of β matters

With β = −1 the operating point sits on the peak of g(D), where dg/dD = 0,
so β barely moves (Δβ = 0.03 over 5000 steps). Initializing at β = −0.5
moves it to a region with slope ≈ 0.4, and β then converges to ≈ −0.57
across all seeds.

![Gain curve](figures/fig_gain_curve.png)
![β trajectories](figures/fig_beta.png)

### Limitations

DN improves both fit and generalization, but the train/val gap grows
(1.19 vs 1.05). Single dataset (Shakespeare, 1.8M tokens), 13M parameters,
hidden width not matched (1536 vs 1585). Scaling behaviour untested.

![Fit vs generalization](figures/fig_gap.png)

## 5 thanks for my AI
Without AI, I wouldn't have had such a joyful time exploring. Most of the code in this repo inherits from my previous project, nanoGPT. The core DN code is handwritten by me, the code for tracking experimental data was written by my AI, and honestly, most of this README's translation was also produced by AI.

Just yesterday, there was an announcement claiming that AI had cracked the Riemann Hypothesis. It made me both excited and a bit sad. It's already hard to imagine what life would be like without AI. Without it, I couldn't have learned this fast, and my life wouldn't be this convenient.

I'll stop writing here. Maybe this repo is just a "garbage project" produced by me and AI, but the joy of free exploration is unforgettable: staring at the loss printing line by line, and sharing the thrill with a friend when the val loss dropped below 3.9 (on another seed).

Trivial, but deeply meaningful to me. The learning journey continues.

