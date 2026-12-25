#!/usr/bin/env python3
"""Generate publication-quality two-panel V-A Noise Robustness figure (IEEE/ICME style)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

out_dir = Path("/home/lxm/Vid2emoMuse/outputs/v3_noise_robustness")
out_png = out_dir / "fig_va_noise_robustness.png"
out_pdf = out_dir / "fig_va_noise_robustness.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.2,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

sigmas = np.array([0.0, 0.1, 0.2, 0.3])

fad = np.array([1.467, 1.649, 1.576, 1.672])
clap = np.array([0.361, 0.358, 0.341, 0.331])

ccc_v = np.array([0.420, 0.463, 0.313, 0.303])
ccc_a = np.array([0.661, 0.633, 0.587, 0.573])
pcc_v = np.array([0.562, 0.553, 0.401, 0.390])
pcc_a = np.array([0.747, 0.728, 0.667, 0.626])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.35), dpi=300)
fig.subplots_adjust(wspace=0.44, left=0.07, right=0.97, top=0.87, bottom=0.17)

# ==============================================================================
# Panel (a): Audio Quality (FAD ↓) & Text Alignment (CLAP ↑) Stability
# ==============================================================================
c_fad = "#1F4E79"
c_clap = "#148F77"

l1 = ax1.plot(sigmas, fad, "-o", color=c_fad, lw=2.0, ms=5.5, label="FAD (↓)", zorder=4)
ax1.axhline(1.698, color=c_fad, ls="--", lw=1.05, alpha=0.65, zorder=2)
ax1.text(0.005, 1.725, "FilmComposer FAD (1.70)", color=c_fad, fontsize=7.3, alpha=0.9)
ax1.axhline(2.094, color="#7F8C8D", ls=":", lw=1.1, alpha=0.85, zorder=2)
ax1.text(0.005, 2.125, "Frozen Backbone FAD (2.09)", color="#566573", fontsize=7.3)

# Clean non-overlapping FAD labels
fad_offsets = [(0.015, 0.055, "bottom"), (0.0, -0.095, "top"), (0.0, 0.045, "bottom"), (0.0, -0.095, "top")]
for x, y, (dx, dy, va) in zip(sigmas, fad, fad_offsets):
    ax1.text(x + dx, y + dy, f"{y:.2f}", ha="center", va=va, fontsize=7.6, color=c_fad, fontweight="bold")

ax1.set_xlabel(r"Input V-A Gaussian Noise ($\sigma$)")
ax1.set_ylabel("FAD (↓ lower is better)", color=c_fad)
ax1.tick_params(axis="y", labelcolor=c_fad)
ax1.set_xticks(sigmas)
ax1.set_xlim(-0.025, 0.325)
ax1.set_ylim(1.10, 2.32)
ax1.grid(True, linestyle="--", alpha=0.25, linewidth=0.6)
ax1.spines["top"].set_visible(False)

ax1_r = ax1.twinx()
l2 = ax1_r.plot(sigmas, clap, "-s", color=c_clap, lw=2.0, ms=5.2, label="CLAP (↑)", zorder=4)
ax1_r.axhline(0.312, color=c_clap, ls="--", lw=1.05, alpha=0.65, zorder=2)
ax1_r.text(0.318, 0.305, "FilmComposer CLAP (0.31)", color=c_clap, fontsize=7.3, ha="right", va="top", alpha=0.92)

for x, y in zip(sigmas, clap):
    ax1_r.text(x, y + 0.007, f"{y:.3f}", ha="center", va="bottom", fontsize=7.4, color=c_clap, fontweight="bold")

ax1_r.set_ylabel("CLAP Score (↑ higher is better)", color=c_clap)
ax1_r.tick_params(axis="y", labelcolor=c_clap)
ax1_r.set_ylim(0.255, 0.420)
ax1_r.spines["top"].set_visible(False)

lines_a = l1 + l2
labels_a = [l.get_label() for l in lines_a]
ax1.legend(lines_a, labels_a, loc="lower left", frameon=True, framealpha=0.94, edgecolor="#D5D8DC")
ax1.set_title("(a) Audio Fidelity & Text Alignment Stability", pad=9, fontweight="bold")

# ==============================================================================
# Panel (b): Continuous Emotion Controllability Graceful Degradation
# ==============================================================================
ax2.axvspan(0.22, 0.28, color="#F4D03F", alpha=0.18, zorder=1)
ax2.text(0.25, 0.805, "Vid2VA\nRMSE", ha="center", va="top", fontsize=7.2, color="#9A7D0A", fontweight="bold")

ax2.plot(sigmas, pcc_a, "-o", color="#B03A2E", lw=2.0, ms=5.2, label="PCC-A (↑)", zorder=4)
ax2.plot(sigmas, ccc_a, "-^", color="#E67E22", lw=2.0, ms=5.4, label="CCC-A (↑)", zorder=4)
ax2.plot(sigmas, pcc_v, "-s", color="#2471A3", lw=2.0, ms=5.0, label="PCC-V (↑)", zorder=4)
ax2.plot(sigmas, ccc_v, "-D", color="#7D3C98", lw=2.0, ms=4.8, label="CCC-V (↑)", zorder=4)

# Reference line: FilmComposer Mean CCC (0.353)
ax2.axhline(0.353, color="#566573", ls="--", lw=1.05, alpha=0.75, zorder=2)
ax2.text(0.318, 0.360, "FilmComposer Mean CCC (0.35)", color="#566573", fontsize=7.1, ha="right", va="bottom")

# Clean endpoint annotations
ax2.text(0.0, pcc_a[0] + 0.018, f"{pcc_a[0]:.2f}", ha="center", fontsize=7.4, color="#B03A2E", fontweight="bold")
ax2.text(0.3, pcc_a[-1] + 0.018, f"{pcc_a[-1]:.2f}", ha="center", fontsize=7.4, color="#B03A2E", fontweight="bold")

ax2.text(0.0, ccc_a[0] - 0.042, f"{ccc_a[0]:.2f}", ha="center", fontsize=7.4, color="#D35400", fontweight="bold")
ax2.text(0.3, ccc_a[-1] - 0.042, f"{ccc_a[-1]:.2f}", ha="center", fontsize=7.4, color="#D35400", fontweight="bold")

ax2.text(0.0, pcc_v[0] + 0.016, f"{pcc_v[0]:.2f}", ha="center", fontsize=7.4, color="#2471A3", fontweight="bold")
ax2.text(0.3, pcc_v[-1] + 0.018, f"{pcc_v[-1]:.2f}", ha="center", fontsize=7.4, color="#2471A3", fontweight="bold")

ax2.text(0.0, ccc_v[0] + 0.018, f"{ccc_v[0]:.2f}", ha="center", fontsize=7.4, color="#7D3C98", fontweight="bold")
ax2.text(0.3, ccc_v[-1] - 0.042, f"{ccc_v[-1]:.2f}", ha="center", fontsize=7.4, color="#7D3C98", fontweight="bold")

ax2.set_xlabel(r"Input V-A Gaussian Noise ($\sigma$)")
ax2.set_ylabel("Correlation (↑ higher is better)")
ax2.set_xticks(sigmas)
ax2.set_xlim(-0.025, 0.325)
ax2.set_ylim(0.20, 0.83)
ax2.grid(True, linestyle="--", alpha=0.25, linewidth=0.6)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, edgecolor="#D5D8DC", columnspacing=0.9, handletextpad=0.45)
ax2.set_title("(b) Affective Controllability vs. V-A Noise", pad=9, fontweight="bold")

fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
print("Saved:", out_png)
print("Saved:", out_pdf)
