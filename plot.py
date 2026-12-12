"""Regenerate the portable figure with NumPy and Matplotlib."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from analyze import analyze
from pathlib import Path

root = Path(__file__).resolve().parent / "results/v1"
summary, _ = analyze(root / "routes.npz", [32, 64, 96, 128])
x = [r["tail"] for r in summary]
fig, ax = plt.subplots(figsize=(10, 5.4))
fig.subplots_adjust(left=0.09, right=0.76, top=0.79, bottom=0.21)
ink = "#152e40"
fig.text(
    0.055,
    0.90,
    "How much routing weight reaches the selected experts?",
    color=ink,
    size=17,
    weight="bold",
)
fig.text(
    0.055,
    0.835,
    "Ergo EXL3 3.25   /   Held-out rows   /   Mean across 63 routed layers",
    color="#48616d",
    size=11,
)
for field, label, color, offset in [
    ("uniform", "Random expectation", "#677783", 0),
    ("contrast_holdout", "Contrast domains", "#8052b3", 0),
    ("tool_holdout", "Tool calls", "#b34c00", 0.012),
    ("keep_holdout", "Keep domains", "#006b67", -0.016),
]:
    y = [r[field] for r in summary]
    ax.plot(
        x,
        y,
        marker="o" if field != "uniform" else None,
        ls="--" if field == "uniform" else "-",
        lw=2.5,
        color=color,
    )
    ax.text(
        131,
        y[-1] + offset,
        f"{label}  {y[-1]:.1%}",
        color=color,
        va="center",
        size=10,
        weight="bold",
    )
ax.set(xticks=x, xlim=(29, 130), ylim=(0, 0.54))
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="y", color="#e3e9ed")
ax.set_axisbelow(True)
ax.tick_params(colors=ink, length=0, pad=7)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Lowest-ranked experts selected per layer (out of 256)", color=ink, labelpad=10)
fig.text(
    0.055,
    0.04,
    "Routing exposure only. No weights changed. Tool calls cover 2,098 held-out tokens including delimiters.",
    size=10,
    color=ink,
)
fig.savefig(root / "exposure.png", dpi=160)
