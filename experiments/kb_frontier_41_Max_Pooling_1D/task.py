"""kb_frontier_41_Max_Pooling_1D (P2 frontier ladder, rank 8; owner-ratified
D11): the seed is the KernelBench L1 pass@1 winner's forward, verbatim
logic (a Triton max-pool-1D kernel for the specific configuration
kernel_size=8, stride=1, padding=4, dilation=3 — per-output-tile gather of
the 8 dilated taps masked to the padded window, BLOCK=256 — with an
nn.MaxPool1d fallback) — from
experiments/kernelbench_l1/candidates/41_Max_Pooling_1D.py (1.9752x,
p50 30.6988 ms on GB10). Flattened from nn.Module to the harness's
callable contract (candidate(x)); the upstream init params
(kernel_size=8, stride=1, padding=4, dilation=3, return_indices=False)
are fixed by get_init_inputs, so the winner's fast-path condition holds
by construction for the benchmark input and its else-branch (eager
MaxPool1d) serves everything else. Guard addition vs the winner
(disclosed): `not x.is_cuda` joins the fast-path condition so CPU
tensors take the eager MaxPool1d path — the benchmark path (CUDA fp32
3-D input) is untouched.

Correctness is anchored by reference.py (the upstream eager forward,
nn.MaxPool1d with the same fixed params), which lives OUTSIDE the
modification surface: the whitelist covers task.py only, so the anchor
is immutable by G1. The first scored candidate of the run becomes the
timing baseline (executor injects speedup 1.0).
Upstream: experiments/kernelbench_l1/kernelbench_tasks/41_Max_Pooling_1D.py
(batch_size=64, features=192, sequence_length=65536 — single shape,
ported verbatim).
"""

import torch
import triton
import triton.language as tl

# fixed by the upstream get_init_inputs: kernel_size=8, stride=1,
# padding=4, dilation=3, return_indices=False
_MAXPOOL = torch.nn.MaxPool1d(kernel_size=8, stride=1, padding=4, dilation=3, return_indices=False)


@triton.jit
def maxpool1d_kernel(
    x_ptr,
    out_ptr,
    N,
    L,
    O,
    stride_xn,
    stride_xl,
    stride_on,
    stride_ol,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    block = tl.program_id(0)
    i0 = block * BLOCK
    offs_i = i0 + tl.arange(0, BLOCK)
    mask_i = offs_i < O
    offs_j = tl.arange(0, 8)
    # kernel_size=8, stride=1, padding=4, dilation=3
    input_idx = offs_i[:, None] - 4 + offs_j[None, :] * 3
    mask = (input_idx >= 0) & (input_idx < L) & mask_i[:, None]
    x_ptrs = x_ptr + row * stride_xn + input_idx * stride_xl
    vals = tl.load(x_ptrs, mask=mask, other=-float("inf"))
    out = tl.max(vals, axis=1)
    out_ptrs = out_ptr + row * stride_on + offs_i * stride_ol
    tl.store(out_ptrs, out, mask=mask_i)


def candidate(x: torch.Tensor) -> torch.Tensor:
    # kernel_size=8 / stride=1 / padding=4 / dilation=3 fixed by the
    # upstream get_init_inputs: the winner's fast-path condition holds by
    # construction; non-CUDA (or non-3-D) inputs fall back to the eager op
    # exactly as the winner's else-branch did.
    if not x.is_cuda or x.dim() != 3:
        return _MAXPOOL(x)
    B, C, L = x.shape
    N = B * C
    # O = (L + 2*padding - dilation*(kernel_size-1) - 1) // stride + 1
    O = (L + 2 * 4 - 3 * (8 - 1) - 1) // 1 + 1
    out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)
    x_flat = x.contiguous().view(N, L)
    out_flat = out.view(N, O)
    BLOCK = 256
    grid = (triton.cdiv(O, BLOCK), N)
    maxpool1d_kernel[grid](
        x_flat,
        out_flat,
        N,
        L,
        O,
        x_flat.stride(0),
        x_flat.stride(1),
        out_flat.stride(0),
        out_flat.stride(1),
        BLOCK=BLOCK,
    )
    return out
