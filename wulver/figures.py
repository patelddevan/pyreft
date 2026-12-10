#!/usr/bin/env python3
"""Generate clean, legible AAAI two-panel figure:
(a) Sub-module delta vs. LoReFT-Block across benchmarks
(b) AQuA Extraction/Truncation failures (LoReFT-Block vs. sub-modules & LoRA)
"""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.28, 1.0]}
)

# --- Panel (a): Delta Accuracy vs. LoReFT-Block (0.043% iso-parameter) ---
benchmarks = ["GSM8K", "SVAMP", "MAWPS", "AQuA"]
delta_attn = [1.74, 0.70, -1.26, -2.75]
delta_mlp  = [1.51, 2.80,  0.00, -4.33]

x = np.arange(len(benchmarks))
w = 0.32
gap = 0.05

bars_attn = ax1.bar(
    x - (w + gap) / 2, delta_attn, width=w, color="#E69F00", edgecolor="black",
    linewidth=0.5, label="LoReFT-Attn", zorder=3
)
bars_mlp = ax1.bar(
    x + (w + gap) / 2, delta_mlp, width=w, color="#009E73", edgecolor="black",
    linewidth=0.5, label="LoReFT-MLP", zorder=3
)

ax1.axhline(0, color="#222222", linewidth=0.9, zorder=4)
ax1.set_xticks(x)
ax1.set_xticklabels(benchmarks)
ax1.set_ylim(-5.6, 4.1)
ax1.set_ylabel(r"$\Delta$ Accuracy vs. LoReFT-Block (pp)")
ax1.set_title("(a) Sub-Module Shift at 0.043% Params", pad=18)
ax1.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Direct labels on bars (nudged slightly outward to prevent collisions)
for bars, dx in ((bars_attn, -0.03), (bars_mlp, 0.03)):
    for b in bars:
        val = b.get_height()
        offset = 0.18 if val >= 0 else -0.22
        va = "bottom" if val >= 0 else "top"
        label = f"{val:+.2f}" if val != 0 else "0.00"
        ax1.text(
            b.get_x() + b.get_width() / 2 + dx, val + offset, label,
            ha="center", va=va, fontsize=6.8, color="#111111"
        )

ax1.legend(
    loc="upper center", bbox_to_anchor=(0.5, 1.13),
    ncol=2, frameon=False, handlelength=1.4, columnspacing=1.2
)

# --- Panel (b): AQuA Extraction / Truncation Failures (out of 254) ---
models = ["LoRA\n(1.028%)", "LoReFT-Attn\n(0.043%)", "LoReFT-MLP\n(0.043%)", "LoReFT-Block\n(0.043%)"]
counts = [50, 50, 49, 37]
pcts   = [100 * c / 254 for c in counts]
colors = ["#D55E00", "#E69F00", "#009E73", "#0072B2"]

y = np.arange(len(models))
hbars = ax2.barh(y, pcts, height=0.55, color=colors, edgecolor="black", linewidth=0.5, zorder=3)

ax2.set_yticks(y)
ax2.set_yticklabels(models)
ax2.set_xlim(0, 27.5)
ax2.set_xlabel("Extraction / Truncation (% of AQuA)")
ax2.set_title("(b) AQuA Format-Failure Rate", pad=18)
ax2.grid(True, axis="x", linestyle=":", alpha=0.45, zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

for bar, c, p in zip(hbars, counts, pcts):
    ax2.text(
        p + 0.5, bar.get_y() + bar.get_height() / 2,
        f"{p:.1f}% ({c})", va="center", ha="left", fontsize=8.2,
        fontweight="bold" if c == 37 else "normal", color="#111111"
    )

plt.tight_layout(w_pad=2.0)
plt.savefig("fig_specialization_and_aqua.pdf", bbox_inches="tight", pad_inches=0.08)
print("Saved fig_specialization_and_aqua.pdf")