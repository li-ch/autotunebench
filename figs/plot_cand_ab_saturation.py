#!/usr/bin/env python3
"""Candidate figure: A/B saturation trajectory (ASI off vs on), task mingpt_gelu_tune.

Data source (frozen, artifact-verified digit-for-digit):
  autoserv/plans/away-2026-09-14-overnight/state/P6_report.md, "Attempt 3"
  per-arm tables (R1 OFF scope 8ea96a70, R2 ON scope 7b1b274a), 2026-09-15.
  Only scored iterations carry a p50 (unscored rejects: bench crash /
  no-valid-diff / correctness fail are absent from the tables and the plot).
  Shared-wall band 2.48-2.50 ms: P6 Attempt 3 frozen readout ("fused-op wall
  ~2.48-2.50 ms", ASI_NULL verdict). Arm bests: OFF 2.4840 ms (it17),
  ON 2.4957 ms (it3).

Usage: python3 figs/plot_cand_ab_saturation.py   (writes figs/cand_ab_saturation.pdf)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- style: paper column width, serif, colorblind-safe (Okabe-Ito) ----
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

# ---- data: iteration -> p50_ms, per P6_report.md Attempt-3 tables ----
# "keep" = committed variant; "rej" = scored but rejected (slower).
OFF = {  # R1, scope 8ea96a70, --no-asi
    1: (2.5111, "keep"), 3: (2.4987, "keep"), 7: (2.5114, "rej"),
    8: (2.5422, "rej"), 12: (2.5083, "keep"), 13: (2.5100, "keep"),
    14: (2.4970, "keep"), 15: (2.4886, "keep"), 17: (2.4840, "keep"),  # arm best
    18: (2.5418, "rej"), 19: (2.5796, "rej"),
}
ON = {  # R2, scope 7b1b274a, ASI on (all 13 keeps carry non-NULL asi)
    1: (2.5764, "keep"), 3: (2.4957, "keep"),  # arm best
    7: (2.5353, "keep"), 8: (2.6030, "rej"), 9: (2.5481, "keep"),
    10: (2.5673, "keep"), 11: (2.5361, "keep"), 12: (2.5291, "keep"),
    13: (2.5580, "keep"), 14: (2.5243, "keep"), 15: (2.5660, "keep"),
    16: (2.5101, "keep"), 17: (2.5552, "keep"), 20: (2.5385, "keep"),
}

fig, ax = plt.subplots(figsize=(3.2, 2.3))

# shared fused-op wall band (frozen readout: 2.48-2.50 ms)
ax.axhspan(2.48, 2.50, color="0.85", zorder=0)

for data, color, label in ((OFF, BLUE, "LLM proposer, no ASI"),
                           (ON, VERMILLION, "LLM proposer + ASI")):
    its = sorted(data)
    keeps = [(i, data[i][0]) for i in its if data[i][1] == "keep"]
    rejs = [(i, data[i][0]) for i in its if data[i][1] == "rej"]
    # running best over scored iterations (saturation trajectory)
    best, run = float("inf"), []
    for i in its:
        best = min(best, data[i][0])
        run.append((i, best))
    ax.step([i for i, _ in run], [v for _, v in run], where="post",
            color=color, lw=0.7, alpha=0.4, zorder=2)
    ax.plot([i for i, _ in rejs], [v for _, v in rejs], "o", mfc="none",
            mec=color, ms=3.5, mew=0.8, zorder=3)
    ax.plot([i for i, _ in keeps], [v for _, v in keeps], "o", mfc=color,
            mec=color, ms=3.5, mew=0.4, zorder=4, label=label)

# arm bests (frozen readouts), labeled below the wall band (data-free strip:
# min plotted p50 = 2.4840, labels sit at y <= 2.470)
ax.plot([17, 17], [2.472, 2.4840], color=BLUE, lw=0.5, zorder=2)
ax.text(17, 2.470, "best 2.4840", ha="center", va="top", fontsize=6.5, color=BLUE)
ax.plot([3, 3], [2.472, 2.4957], color=VERMILLION, lw=0.5, zorder=2)
ax.text(3, 2.470, "best 2.4957", ha="center", va="top", fontsize=6.5,
        color=VERMILLION)

# wall-band label inside the band's left strip (markers there sit >= 2.4957)
ax.text(0.6, 2.4855, "shared fused-op wall 2.48$-$2.50 ms", ha="left", va="center",
        fontsize=6, color="0.25")
ax.text(0.7, 2.627, "filled: kept; open: scored, rejected", ha="left",
        va="top", fontsize=6, color="0.25")

ax.set_xlim(0.5, 20.5)
ax.set_ylim(2.43, 2.63)
ax.set_xticks([1, 5, 10, 15, 20])
ax.set_xlabel("iteration (budget 20 per arm)")
ax.set_ylabel("kernel p50 (ms)")
ax.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2)

fig.tight_layout(pad=0.3)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cand_ab_saturation.pdf")
fig.savefig(out)
print("wrote", out)
