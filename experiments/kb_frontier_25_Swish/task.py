"""kb_frontier_25_Swish (P2 frontier ladder, rank 3): the seed is the
KernelBench L1 pass@1 winner's forward, verbatim logic (the fused
torch.nn.functional.silu op) — from
experiments/kernelbench_l1/candidates/25_Swish.py (2.49x, p50 56.5545 ms
on GB10). Flattened from nn.Module to the harness's callable contract
(candidate(x)); the math is untouched. Correctness is anchored by
reference.py (the upstream eager forward `x * sigmoid(x)`), which lives
OUTSIDE the modification surface: the whitelist covers task.py only, so
the anchor is immutable by G1. The first scored candidate of the run
becomes the timing baseline (executor injects speedup 1.0).
Upstream: experiments/kernelbench_l1/kernelbench_tasks/25_Swish.py
(batch_size=4096, dim=393216 — single shape, ported verbatim).
"""

import torch


def candidate(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(x)
