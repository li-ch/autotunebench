#!/usr/bin/env python3
"""Candidate figure: warm vs flushed measurement regime -- Astra-parity
speedups under Astra's protocol vs L2-flushed do_bench (GB10).

Data source (frozen, artifact-verified digit-for-digit):
  autoserv plans/away-2026-09-14-overnight/state/P4_report.md, stage 3:
  cuda_events speedups from the frozen parity table (L424-428) and the AD3
  do_bench cross-check line (L436-438):
    merge_state   fp16 0.865 / bf16 1.029 ; do_bench 0.971 / 0.973
    fused_add_rmsnorm fp32 1.441         ; do_bench 1.069
    silu_and_mul  fp16 1.529 / bf16 1.288 ; do_bench 0.986 / 0.927
  (speedup of the clean-room Astra-style candidate over the stock SGLang
  kernel of the pinned image; geomean over shapes)

Usage: python3 figs/plot_cand_regime_dumbbell.py   (writes figs/cand_regime_dumbbell.pdf)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, VERMILLION = "#0072B2", "#D55E00"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "legend.frameon": False,
})

# ---- data: (row label, Astra-protocol speedup, flushed do_bench speedup) ----
ROWS = [  # ordered by warm-regime speedup, descending
    ("silu_and_mul\nfp16", 1.529, 0.986),
    ("fused_add_rmsnorm\nfp32", 1.441, 1.069),
    ("silu_and_mul\nbf16", 1.288, 0.927),
    ("merge_state\nbf16", 1.029, 0.973),
    ("merge_state\nfp16", 0.865, 0.971),
]

fig, ax = plt.subplots(figsize=(3.2, 1.9))

ax.axvline(1.0, color="0.2", lw=0.8, zorder=1)

for y, (label, warm, flushed) in enumerate(ROWS):
    ax.plot([flushed, warm], [y, y], color="0.55", lw=1.1, zorder=2)
    ax.plot(warm, y, "o", mfc=BLUE, mec=BLUE, ms=4.5, mew=0.4, zorder=4)
    ax.plot(flushed, y, "s", mfc=VERMILLION, mec=VERMILLION, ms=4.0, mew=0.4,
            zorder=4)
    # side-aware label placement: never straddle the 1.0 reference line
    ax.text(warm + (0.015 if warm >= 1.0 else -0.015), y + 0.22, f"{warm:.3f}",
            ha="left" if warm >= 1.0 else "right", fontsize=6.5, color=BLUE)
    ax.text(flushed + (0.015 if flushed >= 1.0 else -0.015), y - 0.42,
            f"{flushed:.3f}", ha="left" if flushed >= 1.0 else "right",
            fontsize=6.5, color=VERMILLION)

ax.plot([], [], "o", mfc=BLUE, mec=BLUE, ms=4.5,
        label="Astra protocol (cache-warm, CUDA events)")
ax.plot([], [], "s", mfc=VERMILLION, mec=VERMILLION, ms=4.0,
        label="flushed do_bench (L2 flush per rep)")

ax.set_xlim(0.74, 1.66)
ax.set_ylim(-0.7, len(ROWS) + 1.0)
ax.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([r[0] for r in ROWS], fontsize=6.5)
ax.set_xlabel("kernel speedup over stock SGLang kernel ($\\times$)")
ax.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2,
          labelspacing=0.25)

fig.tight_layout(pad=0.3)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cand_regime_dumbbell.pdf")
fig.savefig(out)
print("wrote", out)
