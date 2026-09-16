"""kb_frontier_30_Softsign (P2 frontier ladder, stage 1): the seed is the
KernelBench L1 pass@1 winner's forward, verbatim logic (Triton softsign
kernel with an eager fallback for non-CUDA/non-fp32 inputs) — from
experiments/kernelbench_l1/candidates/30_Softsign.py (3.43x, p50 57.3583
ms on GB10). Flattened from nn.Module to the harness's callable contract
(candidate(x)); the math and the kernel are untouched. Correctness is
anchored by reference.py (the upstream eager forward), which lives
OUTSIDE the modification surface: the whitelist covers task.py only, so
the anchor is immutable by G1. The first scored candidate of the run
becomes the timing baseline (executor injects speedup 1.0).
Upstream: experiments/kernelbench_l1/kernelbench_tasks/30_Softsign.py
(batch_size=4096, dim=393216 — single shape, ported verbatim).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _softsign_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = x / (1.0 + tl.abs(x))
    tl.store(y_ptr + offs, y, mask=mask)


def candidate(x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or x.dtype != torch.float32:
        return x / (1 + torch.abs(x))
    if not x.is_contiguous():
        x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return y
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _softsign_kernel[grid](x, y, n, BLOCK=BLOCK, num_warps=4)
    return y
