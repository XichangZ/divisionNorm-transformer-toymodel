"""从 data/datas.txt（以及可选的 ckpt 权重）画 README 用的对比图。

用法：
    python make_figs.py          # 中文，输出到 ../figures/
    python make_figs.py en       # English, output to ./figures/（随仓库提交）
"""
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LANG = sys.argv[1] if len(sys.argv) > 1 else "zh"
if LANG == "zh":
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures") if LANG == "en" else os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

BPC = 0.3226 / math.log(2)

COLORS = {
    "base":    "#d1495b",
    "dn_r0":   "#1f6fb2",
    "dn_r1":   "#2e8b57",
    "pure_dn": "#e08e26",
}

T = {
    "zh": dict(
        arm_base="传统 GELU FFN",
        arm_r0="FFN + 纯T维DN (r=0)",
        arm_r1="FFN + T维+Rank1 (r=1)",
        arm_pure="纯DN替换GELU (r=16)",
        short_base="传统 FFN",
        short_r0="DN (r=0)",
        short_r1="DN (r=1)",
        short_pure="纯 DN",
        step="step", val="val loss (nat/token)",
        t1a="验证损失曲线（3 种子均值）", t1b="中后期放大（纯 DN 前 2500 步领先，后期过拟合）",
        t2="配对差：各配置相对传统 FFN（最终步 @7000，负 = 更好）",
        y2="Δ val loss（配置 − 传统 FFN）",
        mean_ci="均值 ± 95% CI", seed_pts="单个种子",
        t3a="β 收敛轨迹（3 种子均值）", y3a="β（半饱和偏置）",
        t3b="时间卷积核翻转率（C 维越强，翻转越少）", y3b="核翻转率 (%)",
        b_init="初值 β = −0.50", b_old="旧初值 β = −1.0（卡死峰顶）",
        t4="拟合与泛化：纯 DN 训练集最低，但小语料过拟合最重",
        y4="最终 loss @7000 (nat/token)", train="train", gap="gap",
        t5="增益曲线与真实工作点（去除僵尸层稀释后）",
        x5="D（除数）", y5="g（增益）",
        p_old="旧初值 β=−1.0：斜率 0，学不动",
        p_new="新初值 β=−0.50：斜率 0.48",
        p_pure="纯 DN 收敛 β≈−0.55：斜率 0.41",
        p_out="FFN+DN 收敛 β≈−0.68：斜率 0.25",
        t6a=r"$UV^\top$ 奇异值累积能量（有/无 GELU 对比）",
        x6a="保留秩 k", y6a="累积能量占比 (%)",
        t6b="逐层有效秩（拿掉 GELU 后秩全面拉满）",
        x6b="Transformer 层", y6b="有效秩（满分 16）",
        l_gelu="有 GELU + DN (384 维，坍缩至 Rank-1)",
        l_pure="纯 DN 无 GELU (1464 维，有效秩 10.5–12.4)",
        bar_gelu="GELU + DN (384)", bar_pure="纯 DN (1464)",
        t7a="GPU 优化路线：单步耗时（60 步纯训练测速）",
        t7b="GPU 优化路线：峰值显存（RTX 5060 8 GB）",
        t7c="四组架构完整训练耗时（含评估，ms/step）",
        t7d="四组架构峰值显存开销（MB）",
        y_ms="单步耗时 (ms/step)", y_mb="峰值显存 (MB)",
        opt_s=["基线\n(8头+FP32)", "+ 合并QKV\n& SDPA", "+ bf16\n混合精度", "+ 修β升精度\n& fused"],
        opt_dn="有 DN", opt_base="传统 FFN",
    ),
    "en": dict(
        arm_base="GELU FFN (base)",
        arm_r0="FFN + DN (r=0, T-only)",
        arm_r1="FFN + DN (r=1, T+Rank1)",
        arm_pure="Pure DN (no GELU, r=16)",
        short_base="GELU FFN",
        short_r0="DN (r=0)",
        short_r1="DN (r=1)",
        short_pure="Pure DN",
        step="step", val="val loss (nat/token)",
        t1a="Validation loss (3-seed mean)", t1b="Zoom: Pure DN leads early (≤2500) then overfits",
        t2="Paired Δ val loss vs. GELU FFN (@step 7000, negative = better)",
        y2="Δ val loss (arm − baseline)",
        mean_ci="mean ± 95% CI", seed_pts="individual seed",
        t3a="β trajectories (3-seed mean)", y3a="β (bias parameter)",
        t3b="Kernel sign-flip rate (C-coupling relieves T-kernel)", y3b="kernel flip rate (%)",
        b_init="init β = −0.50", b_old="old init β = −1.0 (stuck at peak)",
        t4="Fit vs. generalization (@step 7000)",
        y4="final loss (nat/token)", train="train", gap="gap",
        t5="Operating points on g(D) = D / (D² + 1)",
        x5="D (divisor)", y5="g (gain)",
        p_old="old init β=−1.0: slope 0 (stuck)",
        p_new="new init β=−0.50: slope 0.48",
        p_pure="Pure DN β≈−0.55: slope 0.41",
        p_out="FFN+DN β≈−0.68: slope 0.25",
        t6a=r"Cumulative singular-value energy of $W = UV^\top$",
        x6a="rank k", y6a="cumulative energy (%)",
        t6b="Per-layer effective rank (max = 16)",
        x6b="Transformer layer", y6b="effective rank",
        l_gelu="GELU + DN (dim=384, collapses to Rank-1)",
        l_pure="Pure DN w/o GELU (dim=1464, eff. rank 10.5–12.4)",
        bar_gelu="GELU + DN (384)", bar_pure="Pure DN (1464)",
        t7a="GPU optimization: step time (train-only benchmark)",
        t7b="GPU optimization: peak VRAM (RTX 5060 8 GB)",
        t7c="4-arm full-run step time (incl. bf16 eval)",
        t7d="4-arm peak VRAM usage (MB)",
        y_ms="step time (ms/step)", y_mb="peak VRAM (MB)",
        opt_s=["Baseline\n(8-Head+FP32)", "+ Fused QKV\n& SDPA", "+ bf16\nAMP", "+ β dtype fix\n& fused AdamW"],
        opt_dn="with DN", opt_base="GELU FFN",
    ),
}[LANG]

# ---------- 解析 data/datas.txt ----------
runs, cur = [], None
for line in open(os.path.join(HERE, "data", "datas.txt"), encoding="utf-8"):
    s = line.strip()
    m = re.match(r"run: s(\d+)_(\w+)\s+rank=(\d+)\s+参数 ([\d,]+)", s)
    if m:
        cur = dict(
            seed=int(m.group(1)),
            tag=m.group(2),
            rank=int(m.group(3)),
            params=int(m.group(4).replace(",", "")),
            unified_eval=("dn_pos=" in s),
            rows=[],
            beta=[],
            flip=[],
            nums=[],
        )
        runs.append(cur)
        continue
    m = re.search(r"step(\d+): train ([\d.]+) \| val ([\d.]+)", s)
    if m and cur:
        cur["rows"].append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
        continue
    m = re.search(r"翻转\s+([\d.]+)%\s+\|\s+漂移\s+[\d.]+\s+\|\s+β\s+([+-][\d.]+)", s)
    if m and cur:
        cur["flip"].append(float(m.group(1)))
        cur["beta"].append(float(m.group(2)))
        continue
    if cur and re.match(r"^\d+\.\d+$", s):
        cur["nums"].append(float(s))

# 统一规范化 arm 名称（兼容早期 s547338 的 A2/A0 标记）
for r in runs:
    if r["tag"] in ("base", "dn_r0", "dn_r1", "dn_r16", "pure_dn"):
        r["arm"] = r["tag"]
    elif r["tag"] == "A0":
        r["arm"] = "dn_r0"
    elif r["tag"] == "A2":
        r["arm"] = "base" if len(r["beta"]) == 0 else "dn_r16"
    else:
        r["arm"] = r["tag"]

ARMS = ["base", "dn_r0", "dn_r1", "pure_dn"]
SEEDS = [547338, 547457, 479337]

by_arm = {}
for arm in ARMS:
    sub = [r for r in runs if r["arm"] == arm and r["seed"] in SEEDS]
    sub = sorted(sub, key=lambda r: SEEDS.index(r["seed"]))
    assert len(sub) == 3, f"Expected 3 seeds for {arm}, got {len(sub)}"
    by_arm[arm] = sub

steps = np.array([x[0] for x in by_arm["base"][0]["rows"]])
vals = {a: np.array([[x[2] for x in r["rows"]] for r in by_arm[a]]) for a in ARMS}
trains = {a: np.array([[x[1] for x in r["rows"]] for r in by_arm[a]]) for a in ARMS}
betas = {a: np.array([r["beta"] for r in by_arm[a]]) for a in ARMS if a != "base"}
flips = {a: np.array([r["flip"] for r in by_arm[a]]) for a in ARMS if a != "base"}

ARM_LABELS = {
    "base": T["arm_base"],
    "dn_r0": T["arm_r0"],
    "dn_r1": T["arm_r1"],
    "pure_dn": T["arm_pure"],
}
SHORT_LABELS = {
    "base": T["short_base"],
    "dn_r0": T["short_r0"],
    "dn_r1": T["short_r1"],
    "pure_dn": T["short_pure"],
}
LS = {"base": "--", "dn_r0": "-", "dn_r1": "-.", "pure_dn": ":"}

# ---------- 图 1: val curves (4 arms, 3 seeds) ----------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
for arm in ARMS:
    c = COLORS[arm]
    for i in range(3):
        ax[0].plot(steps[1:], vals[arm][i, 1:], color=c, lw=0.8, alpha=0.25, ls=LS[arm])
        ax[1].plot(steps[1:], vals[arm][i, 1:], color=c, lw=0.8, alpha=0.25, ls=LS[arm])
    ax[0].plot(steps[1:], vals[arm][:, 1:].mean(0), color=c, lw=2.2, ls=LS[arm], label=ARM_LABELS[arm])
    ax[1].plot(steps[1:], vals[arm][:, 1:].mean(0), color=c, lw=2.2, ls=LS[arm], label=SHORT_LABELS[arm])

ax[0].set_xlim(500, 7000)
ax[0].set_ylim(3.86, 4.86)
ax[1].set_xlim(1500, 7000)
ax[1].set_ylim(3.87, 4.28)
ax[1].axvline(2500, color="gray", ls=":", lw=1.0, alpha=0.7)
for a in ax:
    a.set_xlabel(T["step"])
    a.set_ylabel(T["val"])
    a.grid(alpha=0.25)
    a.legend(fontsize=8, loc="upper right")
ax[0].set_title(T["t1a"], fontsize=10.5)
ax[1].set_title(T["t1b"], fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_val_curves.png"))
plt.close(fig)

# ---------- 图 2: paired diff vs base (@step 7000) ----------
comp_arms = ["dn_r0", "dn_r1", "pure_dn"]
fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=150)
ax.axhline(0, color="k", lw=1.0, ls="--", alpha=0.7)
xs = np.arange(len(comp_arms))

for idx, arm in enumerate(comp_arms):
    diff = vals[arm][:, -1] - vals["base"][:, -1]
    mean, sd = diff.mean(), diff.std(ddof=1)
    ci = 4.303 * sd / math.sqrt(len(diff))
    c = COLORS[arm]
    ax.bar(idx, mean, width=0.45, color=c, alpha=0.25, edgecolor=c, lw=1.4, zorder=2)
    ax.errorbar(
        idx, mean, yerr=ci, fmt="s", color=c, ms=6, lw=1.8, capsize=6, capthick=1.6,
        zorder=4, label=T["mean_ci"] if idx == 0 else None
    )
    jitter = np.array([-0.11, 0.0, 0.11])
    ax.scatter(
        idx + jitter, diff, color=c, s=36, edgecolor="white", lw=0.7, zorder=5,
        label=T["seed_pts"] if idx == 0 else None
    )
    va_off = -8 if mean < 0 else 8
    y_txt = (mean - ci) if mean < 0 else (mean + ci)
    ax.annotate(
        f"{mean:+.4f} ± {ci:.4f}\n({mean * BPC:+.4f} BPC)",
        (idx, y_txt),
        textcoords="offset points",
        xytext=(0, va_off),
        ha="center",
        va="top" if mean < 0 else "bottom",
        fontsize=8.2,
        fontweight="bold",
        color=c,
    )

ax.set_xticks(xs, [SHORT_LABELS[a] for a in comp_arms], fontsize=9.5)
ax.set_ylim(-0.150, 0.160)
ax.set_ylabel(T["y2"])
ax.set_title(T["t2"], fontsize=10)
ax.grid(alpha=0.25, axis="y")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_paired_diff.png"))
plt.close(fig)

# ---------- 图 3: β trajectories + kernel flip rate (2 panels) ----------
fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=150)
evals = steps
for arm in ["dn_r0", "dn_r1", "pure_dn"]:
    c = COLORS[arm]
    for i in range(3):
        ax[0].plot(evals, betas[arm][i], color=c, lw=0.8, alpha=0.25)
        ax[1].plot(evals, flips[arm][i], color=c, lw=0.8, alpha=0.25)
    ax[0].plot(evals, betas[arm].mean(0), color=c, lw=2.2, marker="o", ms=3, label=SHORT_LABELS[arm])
    ax[1].plot(evals, flips[arm].mean(0), color=c, lw=2.2, marker="o", ms=3, label=SHORT_LABELS[arm])

ax[0].axhline(-0.5, color="k", ls=":", lw=1.0, label=T["b_init"])
ax[0].axhline(-1.0, color="#888888", ls="--", lw=1.2, label=T["b_old"])
ax[0].set_ylim(-1.05, -0.45)
ax[0].set_xlabel(T["step"])
ax[0].set_ylabel(T["y3a"])
ax[0].set_title(T["t3a"], fontsize=10.5)
ax[0].legend(fontsize=8, loc="lower right")
ax[0].grid(alpha=0.25)

ax[1].set_ylim(-0.5, 16.0)
ax[1].set_xlabel(T["step"])
ax[1].set_ylabel(T["y3b"])
ax[1].set_title(T["t3b"], fontsize=10.5)
ax[1].legend(fontsize=8, loc="upper left")
ax[1].grid(alpha=0.25)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_beta.png"))
plt.close(fig)

# ---------- 图 4: Fit vs generalization (4 arms) ----------
fig, ax = plt.subplots(figsize=(7.2, 4.1), dpi=150)
x = np.arange(len(ARMS))
tr_mean = [trains[a][:, -1].mean() for a in ARMS]
va_mean = [vals[a][:, -1].mean() for a in ARMS]

ax.bar(x - 0.18, tr_mean, 0.34, label=T["train"], color="#6b9ac4")
ax.bar(x + 0.18, va_mean, 0.34, label="val", color="#c95d63")
for i, (tr_v, va_v) in enumerate(zip(tr_mean, va_mean)):
    ax.annotate(f"{tr_v:.2f}", (i - 0.18, tr_v + 0.03), ha="center", fontsize=8, color="#2b4c6f")
    ax.annotate(f"{va_v:.2f}", (i + 0.18, va_v + 0.03), ha="center", fontsize=8, color="#7d2529")
    ax.annotate(
        f"{T['gap']} {va_v - tr_v:.2f}",
        (i, max(tr_v, va_v) + 0.16),
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color="#222222",
    )

ax.set_xticks(x, [SHORT_LABELS[a] for a in ARMS], fontsize=9)
ax.set_ylim(2.3, 4.60)
ax.set_ylabel(T["y4"])
ax.set_title(T["t4"], fontsize=10)
ax.legend(fontsize=8.5, loc="upper left", ncol=2)
ax.grid(alpha=0.25, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_gap.png"))
plt.close(fig)

# ---------- 图 5: Gain curve with true active operating points ----------
D = np.linspace(-2.4, 2.4, 1201)
fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=150)
ax.plot(D, D / (D ** 2 + 1), color="#1f4e79", lw=2.2, label=r"$g(D)=D/(D^2+1)$")
ax.axhline(0, color="k", lw=0.6)
ax.axvline(0, color="k", lw=0.6)

pts = [
    (-1.00, "#d1495b", T["p_old"],  (-2.32, -0.14)),
    (-0.68, "#1f6fb2", T["p_out"],  (-2.32,  0.08)),
    (-0.55, "#e08e26", T["p_pure"], ( 0.25, -0.48)),
    (-0.50, "#2e8b57", T["p_new"],  ( 0.25, -0.32)),
]
for d0, c, lab, xy in pts:
    y0 = d0 / (d0 ** 2 + 1)
    ax.plot([d0], [y0], "o", color=c, ms=7.5, zorder=4)
    ax.annotate(
        lab, xy=(d0, y0), xytext=xy, fontsize=8, color=c, fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.9, color=c),
    )

ax.set_xlabel(T["x5"])
ax.set_ylabel(T["y5"])
ax.set_title(T["t5"], fontsize=10)
ax.legend(fontsize=8.5, loc="upper left")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_gain_curve.png"))
plt.close(fig)

# ---------- 图 6: SVD rank spectrum (with GELU vs Pure DN) ----------
# 优先从本地 checkpoint 实时计算；如果仓库不含权重文件则使用已记录的实测谱
FALLBACK_GELU_CUM = np.array([
    [96.7, 97.5, 97.9, 98.2, 98.5, 98.8, 99.0, 99.2, 99.3, 99.5, 99.6, 99.7, 99.8, 99.9, 100.0, 100.0],
    [95.8, 96.7, 97.5, 98.1, 98.5, 98.8, 99.0, 99.2, 99.3, 99.5, 99.6, 99.7, 99.8, 99.9, 100.0, 100.0],
    [92.2, 94.4, 96.0, 96.8, 97.4, 97.9, 98.3, 98.6, 98.9, 99.1, 99.3, 99.5, 99.7, 99.8, 99.9, 100.0],
    [78.6, 87.8, 93.6, 95.4, 96.4, 97.1, 97.7, 98.2, 98.6, 98.9, 99.2, 99.4, 99.6, 99.8, 99.9, 100.0],
    [87.7, 91.6, 94.4, 95.7, 96.5, 97.2, 97.8, 98.3, 98.7, 99.0, 99.3, 99.5, 99.7, 99.8, 99.9, 100.0],
    [79.6, 89.3, 92.4, 94.2, 95.5, 96.4, 97.1, 97.8, 98.3, 98.7, 99.1, 99.4, 99.6, 99.8, 99.9, 100.0],
])
FALLBACK_GELU_EFF = np.array([5.62, 6.00, 7.31, 8.67, 8.12, 8.95])
FALLBACK_PURE_CUM = np.array([
    [72.8, 82.0, 87.0, 90.4, 92.0, 93.3, 94.3, 95.2, 96.0, 96.7, 97.4, 98.0, 98.6, 99.1, 99.6, 100.0],
    [56.5, 70.0, 77.5, 82.4, 86.0, 88.8, 91.0, 92.7, 94.1, 95.3, 96.4, 97.3, 98.1, 98.8, 99.4, 100.0],
    [46.2, 63.0, 73.5, 80.5, 85.0, 88.2, 90.6, 92.6, 94.1, 95.3, 96.4, 97.3, 98.1, 98.8, 99.4, 100.0],
    [53.4, 68.0, 77.8, 84.6, 88.0, 90.4, 92.2, 93.6, 94.8, 95.9, 96.8, 97.6, 98.3, 98.9, 99.5, 100.0],
    [49.6, 67.5, 78.5, 86.1, 89.2, 91.4, 93.0, 94.2, 95.3, 96.3, 97.1, 97.8, 98.5, 99.1, 99.6, 100.0],
    [61.3, 74.5, 82.5, 88.1, 90.8, 92.7, 94.0, 95.1, 96.0, 96.8, 97.5, 98.2, 98.8, 99.3, 99.7, 100.0],
])
FALLBACK_PURE_EFF = np.array([10.50, 12.20, 12.39, 11.81, 11.66, 11.24])


def load_svd_stats(ckpt_name, fallback_cum, fallback_eff):
    p = os.path.join(HERE, ckpt_name)
    if not os.path.exists(p):
        return fallback_cum, fallback_eff
    try:
        import torch
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        u_keys = sorted([k for k in sd if ".ffn.net." in k and k.endswith(".U")])
        if len(u_keys) != 6:
            return fallback_cum, fallback_eff
        cums, effs = [], []
        for uk in u_keys:
            U = sd[uk].float()
            V = sd[uk[:-2] + ".V"].float()
            s = torch.linalg.svdvals(U @ V.T)[:U.shape[1]]
            e2 = (s ** 2).numpy()
            cums.append(np.cumsum(e2 / e2.sum() * 100.0))
            pr = s.numpy() / (s.sum().item() + 1e-12)
            pr = pr[pr > 1e-12]
            effs.append(math.exp(-float((pr * np.log(pr)).sum())))
        return np.array(cums), np.array(effs)
    except Exception:
        return fallback_cum, fallback_eff


gelu_cum, gelu_eff = load_svd_stats("ckpt_s479337_A2.pt", FALLBACK_GELU_CUM, FALLBACK_GELU_EFF)
pure_cum, pure_eff = load_svd_stats("ckpt_s547338_pure_dn.pt", FALLBACK_PURE_CUM, FALLBACK_PURE_EFF)

fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=150)
ks = np.arange(1, 17)
ax[0].fill_between(ks, gelu_cum.min(0), gelu_cum.max(0), color=COLORS["dn_r0"], alpha=0.18)
ax[0].plot(ks, gelu_cum.mean(0), color=COLORS["dn_r0"], lw=2.2, marker="o", ms=3.5, label=T["l_gelu"])
ax[0].fill_between(ks, pure_cum.min(0), pure_cum.max(0), color=COLORS["pure_dn"], alpha=0.18)
ax[0].plot(ks, pure_cum.mean(0), color=COLORS["pure_dn"], lw=2.2, marker="s", ms=3.5, label=T["l_pure"])
ax[0].set_xticks([1, 2, 4, 8, 12, 16])
ax[0].set_ylim(40, 102)
ax[0].set_xlabel(T["x6a"])
ax[0].set_ylabel(T["y6a"])
ax[0].set_title(T["t6a"], fontsize=10.2)
ax[0].legend(fontsize=7.8, loc="lower right")
ax[0].grid(alpha=0.25)

layers = np.arange(6)
ax[1].bar(layers - 0.18, gelu_eff, 0.34, color=COLORS["dn_r0"], label=T["bar_gelu"])
ax[1].bar(layers + 0.18, pure_eff, 0.34, color=COLORS["pure_dn"], label=T["bar_pure"])
ax[1].axhline(16, color="gray", ls="--", lw=1.0, alpha=0.7)
for i, (g_e, p_e) in enumerate(zip(gelu_eff, pure_eff)):
    ax[1].annotate(f"{g_e:.1f}", (i - 0.18, g_e + 0.3), ha="center", fontsize=7.8, color=COLORS["dn_r0"])
    ax[1].annotate(f"{p_e:.1f}", (i + 0.18, p_e + 0.3), ha="center", fontsize=7.8, color="#a8620c")
ax[1].set_xticks(layers, [f"L{i}" for i in layers])
ax[1].set_ylim(0, 17.2)
ax[1].set_xlabel(T["x6b"])
ax[1].set_ylabel(T["y6b"])
ax[1].set_title(T["t6b"], fontsize=10.2)
ax[1].legend(fontsize=8.2, loc="upper left")
ax[1].grid(alpha=0.25, axis="y")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_svd_rank.png"))
plt.close(fig)

# ---------- 图 7: GPU compute time & peak VRAM comparison (2x2) ----------
fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.4), dpi=150)

# 上排：四阶段优化对比（60 步纯训练基准实测）
stages = np.arange(4)
opt_dn_ms   = [309.6, 244.7, 124.1, 109.9]
opt_base_ms = [265.2, 201.1,  85.6,  83.0]
opt_dn_mb   = [5900.7, 4149.9, 2825.0, 2611.6]
opt_base_mb = [5198.5, 3446.5, 2253.4, 2253.1]

ax[0, 0].bar(stages - 0.18, opt_dn_ms,   0.34, color=COLORS["dn_r0"], label=T["opt_dn"])
ax[0, 0].bar(stages + 0.18, opt_base_ms, 0.34, color=COLORS["base"],  label=T["opt_base"])
for i, (d_v, b_v) in enumerate(zip(opt_dn_ms, opt_base_ms)):
    ax[0, 0].annotate(f"{d_v:.1f}", (i - 0.18, d_v + 6), ha="center", fontsize=8, color=COLORS["dn_r0"], fontweight="bold")
    ax[0, 0].annotate(f"{b_v:.1f}", (i + 0.18, b_v + 6), ha="center", fontsize=8, color=COLORS["base"])
ax[0, 0].annotate(
    "2.82×", xy=(3 - 0.18, 130), xytext=(2.15, 255),
    fontsize=9.5, fontweight="bold", color=COLORS["dn_r0"],
    arrowprops=dict(arrowstyle="->", lw=1.2, color=COLORS["dn_r0"]),
)
ax[0, 0].set_xticks(stages, T["opt_s"], fontsize=8.2)
ax[0, 0].set_ylim(0, 355)
ax[0, 0].set_ylabel(T["y_ms"])
ax[0, 0].set_title(T["t7a"], fontsize=10.2)
ax[0, 0].legend(fontsize=8.2, loc="upper right")
ax[0, 0].grid(alpha=0.25, axis="y")

ax[0, 1].bar(stages - 0.18, opt_dn_mb,   0.34, color=COLORS["dn_r0"], label=T["opt_dn"])
ax[0, 1].bar(stages + 0.18, opt_base_mb, 0.34, color=COLORS["base"],  label=T["opt_base"])
for i, (d_v, b_v) in enumerate(zip(opt_dn_mb, opt_base_mb)):
    ax[0, 1].annotate(f"{d_v:.0f}", (i - 0.18, d_v + 110), ha="center", fontsize=8, color=COLORS["dn_r0"], fontweight="bold")
    ax[0, 1].annotate(f"{b_v:.0f}", (i + 0.18, b_v + 110), ha="center", fontsize=8, color=COLORS["base"])
ax[0, 1].annotate(
    "−56% VRAM", xy=(3 - 0.18, 2900), xytext=(1.95, 5050),
    fontsize=9.2, fontweight="bold", color=COLORS["dn_r0"],
    arrowprops=dict(arrowstyle="->", lw=1.2, color=COLORS["dn_r0"]),
)
ax[0, 1].set_xticks(stages, T["opt_s"], fontsize=8.2)
ax[0, 1].set_ylim(0, 6800)
ax[0, 1].set_ylabel(T["y_mb"])
ax[0, 1].set_title(T["t7b"], fontsize=10.2)
ax[0, 1].legend(fontsize=8.2, loc="upper right")
ax[0, 1].grid(alpha=0.25, axis="y")

# 下排：四组架构对比（从 datas.txt 统一 bf16-eval 运行实时解析）
arm_ms, arm_mb = [], []
for a in ARMS:
    u_runs = [r for r in by_arm[a] if r["unified_eval"] and len(r["nums"]) >= 2]
    if not u_runs:
        u_runs = [r for r in by_arm[a] if len(r["nums"]) >= 2]
    arm_ms.append(float(np.mean([r["nums"][0] for r in u_runs])))
    arm_mb.append(float(np.mean([r["nums"][1] for r in u_runs])))

ax_x = np.arange(len(ARMS))
bar_colors = [COLORS[a] for a in ARMS]
ax[1, 0].bar(ax_x, arm_ms, 0.52, color=bar_colors, alpha=0.88)
for i, v in enumerate(arm_ms):
    rel = v / arm_ms[0]
    ax[1, 0].annotate(f"{v:.1f} ms\n({rel:.2f}×)", (i, v + 5), ha="center", va="bottom",
                      fontsize=8.2, fontweight="bold", color=bar_colors[i])
ax[1, 0].set_xticks(ax_x, [SHORT_LABELS[a] for a in ARMS], fontsize=9)
ax[1, 0].set_ylim(0, 265)
ax[1, 0].set_ylabel(T["y_ms"])
ax[1, 0].set_title(T["t7c"], fontsize=10.2)
ax[1, 0].grid(alpha=0.25, axis="y")

ax[1, 1].bar(ax_x, arm_mb, 0.52, color=bar_colors, alpha=0.88)
for i, v in enumerate(arm_mb):
    delta = v - arm_mb[0]
    d_str = "base" if i == 0 else f"+{delta:.0f} MB"
    ax[1, 1].annotate(f"{v:.0f} MB\n({d_str})", (i, v + 70), ha="center", va="bottom",
                      fontsize=8.2, fontweight="bold", color=bar_colors[i])
ax[1, 1].set_xticks(ax_x, [SHORT_LABELS[a] for a in ARMS], fontsize=9)
ax[1, 1].set_ylim(0, 4050)
ax[1, 1].set_ylabel(T["y_mb"])
ax[1, 1].set_title(T["t7d"], fontsize=10.2)
ax[1, 1].grid(alpha=0.25, axis="y")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_perf.png"))
plt.close(fig)

# ---------- 打印核对摘要 ----------
print(f"[{LANG}] saved 7 figures to {os.path.abspath(OUT)}")
for arm in comp_arms:
    d = vals[arm][:, -1] - vals["base"][:, -1]
    ci = 4.303 * d.std(ddof=1) / math.sqrt(len(d))
    print(f"  {arm:8s} - base (final): {d.mean():+.4f} ± {ci:.4f} (BPC {d.mean()*BPC:+.4f}) per-seed={np.round(d, 4).tolist()}")
