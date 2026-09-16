#!/usr/bin/env python3
"""Candidate figure: SGLang scheduling search -- throughput-ratio clustering,
n-gram speculative decoding vs none-configs.

Data sources (frozen, artifact-verified digit-for-digit):
  B4 adjudication run (scope f75ffc00), ladder tput ratios, verbatim from
  autoserv plans/2026-09-15-stage2/state/B4_report.md:
    none-configs: 0.9663 (it8), 0.9792 (it4), 0.9947 (it5), 0.9989 (it2),
                  1.0061 (it3)
    NGRAM:        1.2065 (it9, /4/lpm/2048/32), 1.2231 (it1, /3/fcfs/8192/64),
                  1.2538 (it7, repeat of it1), 1.2561 (it6, /2/dfs-weight/2048/16)
  Context NGRAM measurements (open markers; throughput reported verbatim,
  ratio computed against the frozen default 0.2644 req/s, B4_report L139-140):
    B3 smoke  it1 0.3272 req/s (plans/2026-09-15-stage2/state/B3_report.md L74)
    B3 budget it1 0.3241 req/s (B3_report.md L81)
    B4 attempt 1 (d63e1a97) it1 0.3227 req/s (B4_report.md L134-135)
    -> ratios 1.2375, 1.2258, 1.2205; all inside B4's stated 7-measurement
       range 1.2065x-1.2561x (B4_report.md SGLANG_TUNED verdict).
  W2 extension best 1.2753x, verbatim from
  plans/away-2026-09-15-overnight/state/W2_report.md (W2_BEST_TPUT readout).

Usage: python3 figs/plot_cand_sglang_clustering.py   (writes figs/cand_sglang_clustering.pdf)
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

# ---- data ----
NONE = [0.9663, 0.9792, 0.9947, 0.9989, 1.0061]           # B4 f75ffc00 ladder
NGRAM_B4 = [1.2065, 1.2231, 1.2538, 1.2561]               # B4 f75ffc00 ladder
NGRAM_CTX = [1.2205, 1.2258, 1.2375]                      # computed, see docstring
W2_BEST = 1.2753                                           # W2_report verbatim

Y_NGRAM, Y_NONE = 1.0, 0.0
# deterministic vertical offsets so nearby dots stay readable
OFF_NGRAM = {1.2065: 0.00, 1.2205: 0.13, 1.2231: -0.13, 1.2258: 0.22,
             1.2375: -0.04, 1.2538: 0.10, 1.2561: -0.14, 1.2753: 0.00}
OFF_NONE = {0.9663: 0.00, 0.9792: 0.10, 0.9947: -0.10, 0.9989: 0.16, 1.0061: -0.02}

fig, ax = plt.subplots(figsize=(3.2, 1.7))

ax.axvline(1.0, color="0.2", lw=0.8, zorder=1)

for i, v in enumerate(NONE):
    ax.plot(v, Y_NONE + OFF_NONE[v], "o", mfc=BLUE, mec=BLUE, ms=4.5, mew=0.4,
            zorder=4)
for i, v in enumerate(NGRAM_B4):
    ax.plot(v, Y_NGRAM + OFF_NGRAM[v], "o", mfc=BLUE, mec=BLUE, ms=4.5, mew=0.4,
            zorder=4, label="B4 adjudication run" if i == 0 else None)
for i, v in enumerate(NGRAM_CTX):
    ax.plot(v, Y_NGRAM + OFF_NGRAM[v], "o", mfc="none", mec=BLUE, ms=4.5, mew=1.0,
            zorder=4, label="prior scopes (B3, B4 attempt 1)" if i == 0 else None)
ax.plot(W2_BEST, Y_NGRAM + OFF_NGRAM[W2_BEST], "D", mfc=VERMILLION,
        mec=VERMILLION, ms=4.5, zorder=5, label="W2 extension best")

ax.plot([1.2753, 1.2753], [1.06, 1.27], color=VERMILLION, lw=0.5, zorder=2)
ax.text(1.2753, 1.29, "1.2753$\\times$", ha="center", va="bottom", fontsize=6.5,
        color=VERMILLION)
ax.text(1.2561, Y_NGRAM - 0.40, "1.2561$\\times$", ha="center", va="top",
        fontsize=6.5, color=BLUE)
ax.text(1.0, -0.48, "default 1.0$\\times$", ha="center", va="bottom", fontsize=6.5,
        color="0.2")

ax.set_xlim(0.935, 1.315)
ax.set_ylim(-0.55, 1.55)
ax.set_xticks([0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
ax.set_yticks([Y_NONE, Y_NGRAM])
ax.set_yticklabels(["no\nspeculation", "n-gram\nspeculation"], fontsize=7)
ax.set_xlabel("throughput ratio vs SGLang default ($\\times$)")
ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2,
          labelspacing=0.25, fontsize=6)

fig.tight_layout(pad=0.3)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cand_sglang_clustering.pdf")
fig.savefig(out)
print("wrote", out)
