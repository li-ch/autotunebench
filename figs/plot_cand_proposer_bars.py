#!/usr/bin/env python3
"""Candidate figure: proposer efficacy -- usable scored iterations per arm (of 20).

Data sources (frozen, artifact-verified digit-for-digit):
  LLM no ASI 11/20 : autoserv plans/away-2026-09-14-overnight/state/P6_report.md
                     Attempt 3, R1 totals ("Usable scored: 11/20").
  LLM + ASI  14/20 : P6_report.md Attempt 3, R2 totals ("Usable scored: 14/20").
  Random     3/20  : plans/2026-09-15-stage2/state/B1_report.md primary run
                     totals ("Usable scored 3/20", task mingpt_gelu_tune).
  Random (Softsign task) 10/20 : B1_report.md ladder continuation
                     ("Usable scored 10/20", task kb_frontier_30_Softsign).
  Usability bar 15/20 : P6 Attempt 3 ARM_INVALID ("11 < 15", "14 < 15");
                     B1 ladder ("10/20 usable < 15").

Usage: python3 figs/plot_cand_proposer_bars.py   (writes figs/cand_proposer_bars.pdf)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, SKY, VERMILLION, ORANGE = "#0072B2", "#56B4E9", "#D55E00", "#E69F00"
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

# ---- data: (label, usable iterations of 20, color) ----
ARMS = [
    ("LLM\nno ASI", 11, BLUE),
    ("LLM\n+ ASI", 14, SKY),
    ("Random\n(GELU task)", 3, VERMILLION),
    ("Random\n(Softsign task)", 10, ORANGE),
]
BAR15 = 15  # pre-registered usability bar (15 of 20)

fig, ax = plt.subplots(figsize=(3.2, 2.1))

xs = range(len(ARMS))
ax.bar(xs, [v for _, v, _ in ARMS], width=0.55,
       color=[c for _, _, c in ARMS], edgecolor="black", linewidth=0.5)
for x, (_, v, _) in zip(xs, ARMS):
    ax.text(x, v + 0.4, str(v), ha="center", va="bottom", fontsize=7)

ax.axhline(BAR15, color="0.2", lw=0.8, ls=(0, (4, 2)))
ax.text(3.42, BAR15 + 0.25, "usability bar (15)", ha="right", va="bottom",
        fontsize=6.5, color="0.2")

ax.set_xticks(list(xs))
ax.set_xticklabels([n for n, _, _ in ARMS], fontsize=6.5)
ax.set_ylim(0, 20)
ax.set_yticks([0, 5, 10, 15, 20])
ax.set_ylabel("usable scored iterations (of 20)")

fig.tight_layout(pad=0.3)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cand_proposer_bars.pdf")
fig.savefig(out)
print("wrote", out)
