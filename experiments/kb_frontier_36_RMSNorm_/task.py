"""kb_frontier_36_RMSNorm_ (P2 frontier ladder, rank 4): the seed is the
KernelBench L1 pass@1 winner's forward, verbatim logic (Triton RMSNorm
kernel over the channel dim with an eager fallback) — from
experiments/kernelbench_l1/candidates/36_RMSNorm_.py (2.47x, p50 69.4999
ms on GB10). Flattened from nn.Module (num_features=64, eps=1e-5 fixed by
the upstream get_init_inputs) to the harness's callable contract
(candidate(x)); the math and the kernel are untouched. Correctness is
anchored by reference.py (the upstream eager forward), which lives
OUTSIDE the modification surface: the whitelist covers task.py only, so
the anchor is immutable by G1. The first scored candidate of the run
becomes the timing baseline (executor injects speedup 1.0).
Upstream: experiments/kernelbench_l1/kernelbench_tasks/36_RMSNorm_.py
(batch_size=112, features=64, dim1=512, dim2=512 — single shape, ported
verbatim).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    y_ptr,
    M,
    eps,
    stride_n,
    stride_c,
    stride_m,
    C: tl.constexpr,
    C_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, C_POW2)
    mask_m = offs_m < M
    mask_c = offs_c < C
    mask = mask_c[:, None] & mask_m[None, :]
    x_offsets = n * stride_n + offs_c[:, None] * stride_c + offs_m[None, :] * stride_m
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
    x_sq = x * x
    sum_sq = tl.sum(x_sq, axis=0)
    mean_sq = sum_sq / C
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    y = x * rstd[None, :]
    tl.store(y_ptr + x_offsets, y, mask=mask)


def candidate(x: torch.Tensor) -> torch.Tensor:
    eps = 1e-5  # upstream default (get_init_inputs: num_features only)
    if not x.is_cuda:
        rms = torch.sqrt(torch.mean(x**2, dim=1, keepdim=True) + eps)
        return x / rms

    if not x.is_contiguous():
        x = x.contiguous()

    N, C = x.shape[0], x.shape[1]
    M = x.numel() // (N * C)
    x_flat = x.view(N, C, M)
    y_flat = torch.empty_like(x_flat)

    C_POW2 = triton.next_power_of_2(C)
    BLOCK_M = 128
    grid = (triton.cdiv(M, BLOCK_M), N)
    _rmsnorm_kernel[grid](
        x_flat,
        y_flat,
        M,
        eps,
        x_flat.stride(0),
        x_flat.stride(1),
        x_flat.stride(2),
        C=C,
        C_POW2=C_POW2,
        BLOCK_M=BLOCK_M,
        num_warps=8,
    )
    return y_flat.view_as(x)
