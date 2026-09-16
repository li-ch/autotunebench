"""mingpt_gelu_tune (P1): paper-grade A/B task ported from KernelBench L1
88_MinGPTNewGelu — the biggest honest headroom in the L1 set (eager p50
≈ 47 ms on GB10; its pass@1 candidate hit 9.0×).

The candidate starts as a FAITHFUL PORT of the upstream Model.forward
(the tanh-GELU formula exactly as karpathy/minGPT writes it, including
torch.pow(x, 3.0) and the math.sqrt constant) — deliberately NOT an
optimization, so the measured headroom over eager is real. Correctness is
anchored by reference.py (F.gelu tanh), which lives OUTSIDE the
modification surface: the whitelist covers task.py only, so the anchor is
immutable by G1. The first scored candidate of each arm becomes that
arm's timing baseline (executor injects speedup 1.0).
Upstream: experiments/kernelbench_l1/kernelbench_tasks/88_MinGPTNewGelu.py
(batch_size=8192, dim=8192 — single shape, ported verbatim).
"""

import math

import torch


def candidate(x: torch.Tensor) -> torch.Tensor:
    return (
        0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))
    )
