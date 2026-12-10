import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import NullFormatter

# ---------------------------------------------------------------------
# 1. Exact data points: (label, params_pct, avg_acc, family)
#    family: "reft" (coral red) or "peft" (cyan)
# ---------------------------------------------------------------------
DATA_3B = [
    ("LoRA",         1.028, 58.98, "peft"),
    ("LoReFT-Block", 0.043, 51.31, "reft"),
    ("LoReFT-MLP",   0.043, 51.30, "reft"),
    ("LoReFT-Attn",  0.043, 50.91, "reft"),
]

# Exact values from Wu et al. (2024a), Table 2 (MATH10K macro-avg)
DATA_7B = [
    ("PrefT",    0.039, 35.0, "peft"),
    ("AdapterS", 1.953, 44.6, "peft"),
    ("AdapterP", 3.542, 46.4, "peft"),
    ("LoRA",     0.826, 46.9, "peft"),
    ("DiReFT",   0.031, 40.6, "reft"),
    ("LoReFT",   0.031, 42.6, "reft"),
]

DATA_13B = [
    ("PrefT",    0.031, 38.8, "peft"),
    ("AdapterS", 1.586, 48.9, "peft"),
    ("AdapterP", 2.894, 50.2, "peft"),
    ("LoRA",     0.670, 51.1, "peft"),
    ("DiReFT",   0.025, 48.0, "reft"),
    ("LoReFT",   0.025, 49.6, "reft"),
]

# Colors matching the original ReFT plot
COLORS = {
    "reft": "#DE5B4E",
    "peft": "#4CC4D4",
}

# Set to False for a cleaner AAAI figure without the outer frame / black tab
SHOW_BANNER_AND_BOX = True


def style_panel(ax, title, yticks, ylim):
    ax.set_facecolor("#F2F2F2")
    ax.set_xscale("log")
    ax.set_xlim(0.022, 4.8)
    ax.set_ylim(*ylim)

    xticks = [0.03, 0.10, 0.30, 1.00, 3.00]
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{t:.2f}%" for t in xticks], rotation=45, ha="right", fontsize=10, color="#333333")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)

    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:.1f}" if isinstance(y, float) else f"{y}" for y in yticks], fontsize=10, color="#333333")

    ax.tick_params(axis="both", which="major", direction="out", length=5, width=1.6, colors="#222222")
    ax.grid(True, which="major", color="white", linewidth=1.6, zorder=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(title, fontsize=13.5, pad=8, color="#111111")


def plot_points(ax, data, label_offsets, leader_labels=None):
    """
    label_offsets: dict[label -> (dx_pts, dy_pts, ha, va)]
    leader_labels: set of labels that should draw a subtle leader line
    """
    leader_labels = leader_labels or set()
    for label, x, y, family in data:
        color = COLORS[family]
        ax.scatter(x, y, s=55, color=color, zorder=4)

        dx, dy, ha, va = label_offsets[label]
        arrowprops = (
            dict(arrowstyle="-", color=color, lw=0.8, alpha=0.8, shrinkA=0, shrinkB=4)
            if label in leader_labels
            else None
        )
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            color=color,
            fontsize=11,
            ha=ha,
            va=va,
            arrowprops=arrowprops,
            zorder=5,
        )


# ---------------------------------------------------------------------
# 2. Build the 3-panel figure
# ---------------------------------------------------------------------
plt.rcParams["font.family"] = "DejaVu Sans"

fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0))
fig.patch.set_facecolor("white")

# Leave room at top/sides if drawing the black "Arithmetic" banner + border
if SHOW_BANNER_AND_BOX:
    plt.subplots_adjust(left=0.075, right=0.975, top=0.76, bottom=0.19, wspace=0.28)
else:
    plt.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.19, wspace=0.28)

# --- Panel 1: Llama-3.2-3B (Ours) ---
# Y-span (~13 pts) matches LLaMA 7B and 13B so visual slopes are comparable.
# Leader lines separate the three tightly clustered 0.043% LoReFT points cleanly.
style_panel(axes[0], "Llama-3.2-3B (Ours)", yticks=[48.0, 51.0, 54.0, 57.0, 60.0], ylim=(47.2, 60.5))
plot_points(
    axes[0],
    DATA_3B,
    label_offsets={
        "LoRA":         (-6,   0, "right", "center"),
        "LoReFT-Block": (22,  26, "left",  "center"),
        "LoReFT-MLP":   (22,   0, "left",  "center"),
        "LoReFT-Attn":  (22, -24, "left",  "center"),
    },
    leader_labels={"LoReFT-Block", "LoReFT-MLP", "LoReFT-Attn"},
)
axes[0].set_ylabel("Macro-Avg Accuracy (%)", fontsize=10.5, color="#222222", labelpad=6)

# --- Panel 2: LLaMA 7B (Wu et al., 2024a) ---
style_panel(axes[1], "LLaMA 7B (Wu et al.)", yticks=[35.0, 37.5, 40.0, 42.5, 45.0], ylim=(34.4, 47.6))
plot_points(
    axes[1],
    DATA_7B,
    label_offsets={
        "LoRA":     (-6,  0, "right", "center"),
        "AdapterP": (-6, -7, "right", "top"),
        "AdapterS": (-6, -6, "right", "top"),
        "LoReFT":   ( 6,  2, "left",  "bottom"),
        "DiReFT":   ( 6,  2, "left",  "bottom"),
        "PrefT":    ( 6,  2, "left",  "bottom"),
    },
)

# --- Panel 3: LLaMA 13B (Wu et al., 2024a) ---
style_panel(axes[2], "LLaMA 13B (Wu et al.)", yticks=[39, 42, 45, 48, 51], ylim=(38.2, 51.8))
plot_points(
    axes[2],
    DATA_13B,
    label_offsets={
        "LoRA":     (-6,  0, "right", "center"),
        "AdapterP": (-6, -5, "right", "top"),
        "AdapterS": (-6, -7, "right", "top"),
        "LoReFT":   ( 6,  0, "left",  "center"),
        "DiReFT":   ( 6,  0, "left",  "center"),
        "PrefT":    ( 6,  2, "left",  "bottom"),
    },
)

# Shared x-axis label
fig.text(0.525, 0.035, "Trainable Parameters (% of Backbone, Log Scale)", ha="center", fontsize=10.5, color="#222222")

# Optional outer box + "Arithmetic" black header tab matching the reference image
if SHOW_BANNER_AND_BOX:
    box = patches.Rectangle(
        (0.012, 0.015), 0.976, 0.855,
        linewidth=1.6, edgecolor="black", facecolor="none",
        transform=fig.transFigure, zorder=10,
    )
    fig.add_artist(box)

    fig.text(
        0.012, 0.88, " Arithmetic ",
        fontsize=15, color="white", ha="left", va="bottom",
        bbox=dict(facecolor="black", edgecolor="black", boxstyle="square,pad=0.22"),
        transform=fig.transFigure, zorder=11,
    )

# Save vector PDF (for LaTeX) and PNG (for quick preview)
plt.savefig("fig_arithmetic_scaling.pdf", bbox_inches="tight", dpi=300)
plt.savefig("fig_arithmetic_scaling.png", bbox_inches="tight", dpi=300)
plt.show()