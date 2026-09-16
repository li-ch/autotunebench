#!/usr/bin/env python3
"""Candidate figure: KernelBench L1 pass@1 per-task speedup distribution.

Data source (frozen, artifact-verified digit-for-digit):
  autoserv/experiments/kernelbench_l1/results/l1_run.json -- the 51 honest
  tasks (53 correct minus the 2 quarantined identity-cheat anomalies
  19_ReLU / 20_LeakyReLU at ~61,000x, excluded per the >10x anomaly breaker).
  The values below are the JSON speedups at full precision; they render
  identically in results/TABLE.md.
  Reference lines: median 1.0001x (honest-51 median, element 26;
  l1_run.json median_speedup field over the 53 correct tasks; the median of
  the 51 honest tasks alone is 1.0001x, TABLE.md L3 -- both figures stand
  per the D8 note, deliberately not reconciled) and the 1.2x acceptance bar
  (README.md L34-36). Distribution cross-check: 24 below 1.0x / 15 in
  [1.0,1.2) / 12 at >=1.2x (README.md L36-37).

Usage: python3 figs/plot_cand_kb_distribution.py   (writes figs/cand_kb_distribution.pdf)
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

# ---- data: (task, speedup) for the 51 honest tasks, from l1_run.json ----
TASKS = [
    ("10_3D_tensor_matrix_multiplication", 1.0118),
    ("11_4D_tensor_matrix_multiplication", 1.0167),
    ("12_Matmul_with_diagonal_matrices_", 0.5115),
    ("13_Matmul_for_symmetric_matrices", 1.009),
    ("16_Matmul_with_transposed_A", 0.9904),
    ("17_Matmul_with_transposed_B", 1.34),
    ("18_Matmul_with_transposed_both", 1.0199),
    ("1_Square_matrix_multiplication_", 0.9861),
    ("21_Sigmoid", 0.9836),
    ("22_Tanh", 1.0),
    ("23_Softmax", 1.3026),
    ("24_LogSoftmax", 1.2824),
    ("25_Swish", 2.4874),
    ("26_GELU_", 0.9985),
    ("27_SELU_", 0.4879),
    ("28_HardSigmoid", 1.0008),
    ("29_Softplus", 0.9892),
    ("2_Standard_matrix_multiplication_", 0.9557),
    ("30_Softsign", 3.4292),
    ("31_ELU", 1.0001),
    ("33_BatchNorm", 0.6464),
    ("34_InstanceNorm", 0.9978),
    ("36_RMSNorm_", 2.4681),
    ("37_FrobeniusNorm_", 0.6036),
    ("38_L1Norm_", 1.0038),
    ("39_L2Norm_", 0.8571),
    ("3_Batched_matrix_multiplication", 0.4255),
    ("41_Max_Pooling_1D", 1.9752),
    ("43_Max_Pooling_3D", 0.9916),
    ("44_Average_Pooling_1D", 0.5833),
    ("45_Average_Pooling_2D", 1.0006),
    ("48_Mean_reduction_over_a_dimension", 1.0005),
    ("4_Matrix_vector_multiplication_", 0.9991),
    ("52_Argmin_over_a_dimension", 0.9685),
    ("53_Min_reduction_over_a_dimension", 0.9941),
    ("5_Matrix_scalar_multiplication", 0.9996),
    ("6_Matmul_with_large_K_dimension_", 1.0091),
    ("88_MinGPTNewGelu", 8.995),
    ("89_cumsum", 1.0881),
    ("8_Matmul_with_irregular_shapes_", 1.0021),
    ("90_cumprod", 1.106),
    ("91_cumsum_reverse", 0.999),
    ("92_cumsum_exclusive", 3.3183),
    ("93_masked_cumsum", 1.9748),
    ("94_MSELoss", 1.4795),
    ("95_CrossEntropyLoss", 2.1218),
    ("96_HuberLoss", 0.6435),
    ("97_ScaledDotProductAttention", 1.0135),
    ("98_KLDivLoss", 0.9963),
    ("99_TripletMarginLoss", 0.9966),
    ("9_Tall_skinny_matrix_multiplication_", 0.9781),
]
assert len(TASKS) == 51
speedups = sorted(v for _, v in TASKS)

MEDIAN = 1.0001  # honest-51 median (element 26, task 31_ELU); reconciliation in protocol-notes 2026-09-16
BAR = 1.2        # pre-registered acceptance bar (README.md L34-36)

fig, ax = plt.subplots(figsize=(3.2, 2.2))

# empirical CDF on a log x-axis
ys = [(i + 1) / len(speedups) for i in range(len(speedups))]
ax.step(speedups, ys, where="post", color=BLUE, lw=1.0, zorder=3)

ax.axvline(MEDIAN, color="0.2", lw=0.7, ls="-", zorder=2)
ax.axvline(BAR, color=VERMILLION, lw=0.7, ls="--", zorder=2)
ax.text(0.982, 0.66, "median\n1.0001$\\times$", ha="right", va="top",
        fontsize=6.5, color="0.2", linespacing=1.15)
ax.text(1.235, 0.45, "1.2$\\times$\nbar", ha="left", va="bottom", fontsize=6.5,
        color=VERMILLION, linespacing=1.15)
ax.text(0.43, 0.965, "51 honest tasks\n(2 identity cheats\nquarantined)", fontsize=6.5,
        color="0.25", va="top", linespacing=1.15)

ax.set_xscale("log")
ax.set_xlim(0.4, 11)
ax.set_ylim(0, 1.05)
ax.set_xticks([0.5, 1, 2, 5, 10])
ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
ax.set_xlabel("per-task speedup over eager PyTorch ($\\times$)")
ax.set_ylabel("fraction of tasks $\\leq$ speedup")
ax.minorticks_off()

fig.tight_layout(pad=0.3)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cand_kb_distribution.pdf")
fig.savefig(out)
print("wrote", out)
