"""从 data/datas.txt 画 README 用的对比图。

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

T = {
    "zh": dict(mean="均值", ci="95% CI", dn="有 DN", base="传统 FFN", seeds="seeds 均值",
               seed="seed", step="step", val="val loss (nat/token)",
               t1="验证损失：全部 6 次运行", t1b="尾部放大（细线 = 单个种子）",
               t2="配对比对：3 个种子全部同向（负 = DN 更好）", y2="Δ val loss（DN − 传统）",
               t3="β 的收敛轨迹：三个种子落到同一点", y3="β（初始化参数）",
               b_init="初始化 β = −0.5", b_old="旧初始化 β = −1（不收敛）",
               t4="拟合与泛化：DN 两边都更低，但 gap 更大", y4="最终 loss (nat/token)",
               train="train", gap="gap",
               t5="把工作点从峰顶挪开：斜率从 0 变成 0.38",
               x5="D（除数）", y5="g（增益）",
               p_old="旧初始化 β=−1：斜率 0，学不动",
               p_new="新初始化 β=−0.5：斜率 0.48",
               p_end="收敛点 β≈−0.57：斜率 0.38"),
    "en": dict(mean="mean", ci="95% CI", dn="with DN", base="GELU FFN", seeds="seeds mean",
               seed="seed", step="step", val="val loss (nat/token)",
               t1="Validation loss: all six runs", t1b="Tail zoom (thin = individual seed)",
               t2="Paired comparison: all 3 seeds agree (negative = DN better)", y2="Δ val loss (DN − baseline)",
               t3="β converges to the same point across seeds", y3="β (initialization parameter)",
               b_init="init β = −0.5", b_old="old init β = −1 (never moves)",
               t4="Fit vs. generalization", y4="final loss (nat/token)",
               train="train", gap="gap",
               t5="Moving the operating point off the peak: slope 0 → 0.38",
               x5="D (divisor)", y5="g (gain)",
               p_old="old init β=−1: slope 0, cannot learn",
               p_new="new init β=−0.5: slope 0.48",
               p_end="converged β≈−0.57: slope 0.38"),
}[LANG]

P_DN, P_TRAD = 13_271_736, 13_272_030
BLUE, RED = "#1f6fb2", "#d1495b"
BPC = 0.3226 / math.log(2)

# ---------- 解析 ----------
runs, cur = [], None
for line in open(os.path.join(HERE, "data", "datas.txt"), encoding="utf-8"):
    s = line.strip()
    m = re.match(r"run: s(\d+)_\w+\s+rank=\d+\s+参数 ([\d,]+)", s)
    if m:
        cur = dict(seed=int(m.group(1)), params=int(m.group(2).replace(",", "")), rows=[], beta=[])
        runs.append(cur)
        continue
    m = re.search(r"step(\d+): train ([\d.]+) \| val ([\d.]+)", s)
    if m and cur:
        cur["rows"].append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
        continue
    m = re.search(r"β ([+-][\d.]+)", s)
    if m and cur:
        cur["beta"].append(float(m.group(1)))

for r in runs:
    r["arm"] = "DN" if r["params"] == P_DN else "base"

dn = sorted([r for r in runs if r["arm"] == "DN"], key=lambda r: r["seed"])
tr = sorted([r for r in runs if r["arm"] == "base"], key=lambda r: r["seed"])
steps = [x[0] for x in dn[0]["rows"]]
v_dn = np.array([[x[2] for x in r["rows"]] for r in dn])
v_tr = np.array([[x[2] for x in r["rows"]] for r in tr])
t_dn = np.array([[x[1] for x in r["rows"]] for r in dn])
t_tr = np.array([[x[1] for x in r["rows"]] for r in tr])

# ---------- 图 1 ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
for i in range(len(dn)):
    ax[0].plot(steps, v_dn[i], color=BLUE, lw=1, alpha=.45)
    ax[1].plot(steps, v_dn[i], color=BLUE, lw=1, alpha=.45)
for i in range(len(tr)):
    ax[0].plot(steps, v_tr[i], color=RED, lw=1, alpha=.45, ls="--")
    ax[1].plot(steps, v_tr[i], color=RED, lw=1, alpha=.45, ls="--")
ax[0].plot(steps, v_dn.mean(0), color=BLUE, lw=2.4, label=f"{T['dn']} ({len(dn)} {T['seeds']})")
ax[0].plot(steps, v_tr.mean(0), color=RED, lw=2.4, ls="--", label=f"{T['base']} ({len(tr)} {T['seeds']})")
ax[1].plot(steps, v_dn.mean(0), color=BLUE, lw=2.4, label=T["dn"])
ax[1].plot(steps, v_tr.mean(0), color=RED, lw=2.4, ls="--", label=T["base"])
ax[1].set_xlim(3000, 7000)
ax[1].set_ylim(3.86, 4.02)
for a in ax:
    a.set_xlabel(T["step"])
    a.set_ylabel(T["val"])
    a.grid(alpha=.25)
    a.legend(fontsize=8, loc="upper right")
ax[0].set_title(T["t1"])
ax[1].set_title(T["t1b"])
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_val_curves.png"))

# ---------- 图 2 ----------
diff = v_dn[:, -1] - v_tr[:, -1]
mean, sd = diff.mean(), diff.std(ddof=1)
ci = 4.303 * sd / math.sqrt(len(diff))
fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=150)
x = np.arange(len(diff))
ax.axhspan(mean - ci, mean + ci, color=RED, alpha=.12, label=f"{T['ci']} ±{ci:.4f}")
ax.axhline(mean, color=RED, lw=1.6, label=f"{T['mean']} {mean:+.4f}")
ax.axhline(0, color="k", lw=.9)
ax.plot(x, diff, "o", ms=9, color=BLUE, zorder=3)
for xi, d in zip(x, diff):
    ax.annotate(f"{d:+.4f}", (xi, d), textcoords="offset points", xytext=(0, -16),
                ha="center", fontsize=8)
ax.set_xticks(x, [f"{T['seed']} {r['seed']}" for r in dn], fontsize=8)
ax.set_ylim(-0.075, 0.005)
ax.set_ylabel(T["y2"])
ax.set_title(T["t2"])
ax.legend(fontsize=8, loc="lower left")
ax.grid(alpha=.25, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_paired_diff.png"))

# ---------- 图 3 ----------
fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=150)
evals = list(range(0, 500 * len(dn[0]["beta"]), 500))
for i, r in enumerate(dn):
    ax.plot(evals, r["beta"], marker="o", ms=3, lw=1.2, color=BLUE,
            alpha=.5 + .2 * i, label=f"{T['seed']} {r['seed']}")
ax.axhline(-0.5, color="k", ls=":", lw=1, label=T["b_init"])
ax.axhline(-1.0, color=RED, ls="--", lw=1.2, label=T["b_old"])
ax.set_xlabel(T["step"])
ax.set_ylabel(T["y3"])
ax.set_title(T["t3"])
ax.legend(fontsize=8)
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_beta.png"))

# ---------- 图 4 ----------
fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=150)
labels = [T["dn"], T["base"]]
tr_mean = [t_dn[:, -1].mean(), t_tr[:, -1].mean()]
va_mean = [v_dn[:, -1].mean(), v_tr[:, -1].mean()]
x = np.arange(2)
ax.bar(x - .18, tr_mean, .34, label=T["train"], color="#7aa6c2")
ax.bar(x + .18, va_mean, .34, label="val", color="#c25a67")
for i, (a, b) in enumerate(zip(tr_mean, va_mean)):
    ax.annotate(f"{T['gap']} {b - a:.2f}", (i, max(a, b) + .10), ha="center", fontsize=9)
ax.set_xticks(x, labels)
ax.set_ylim(2.5, 4.45)
ax.set_ylabel(T["y4"])
ax.set_title(T["t4"])
ax.legend(fontsize=8)
ax.grid(alpha=.25, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_gap.png"))

# ---------- 图 5 ----------
D = np.linspace(-2.4, 2.4, 1201)
fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=150)
ax.plot(D, D / (D ** 2 + 1), color="#1f4e79", lw=2, label=r"$g=D/(D^2+1)$")
ax.axhline(0, color="k", lw=.6)
ax.axvline(0, color="k", lw=.6)
for d0, c, lab, xy in [(-1.0, RED, T["p_old"], (-2.3, 0.05)),
                       (-0.50, "#2e7d32", T["p_new"], (-2.3, 0.38)),
                       (-0.57, BLUE, T["p_end"], (-2.3, 0.22))]:
    y0 = d0 / (d0 ** 2 + 1)
    ax.plot([d0], [y0], "o", color=c, ms=8, zorder=3)
    ax.annotate(lab, xy=(d0, y0), xytext=xy, fontsize=8, color=c,
                arrowprops=dict(arrowstyle="->", lw=.8, color=c))
ax.set_xlabel(T["x5"])
ax.set_ylabel(T["y5"])
ax.set_title(T["t5"])
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_gain_curve.png"))

print(f"[{LANG}] diff={np.round(diff, 4).tolist()} mean={mean:+.4f} sd={sd:.4f} ci=±{ci:.4f}")
print(f"[{LANG}] BPC diff = {mean * BPC:+.4f}")
print("saved to", os.path.abspath(OUT))
