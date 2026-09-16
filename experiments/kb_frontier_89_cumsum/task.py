"""kb_frontier_89_cumsum (P2 frontier ladder, rank 7): the seed is the
KernelBench L1 pass@1 winner's forward, verbatim logic (a Triton
row-parallel inclusive cumsum kernel: per-row sequential
sweep over N in BLOCK_N=1024 tiles with a fp32 carry, tl.cumsum inside a
tile) — from experiments/kernelbench_l1/candidates/89_cumsum.py (1.0881x,
p50 39.3057 ms on GB10). Flattened from nn.Module to the harness's
callable contract (candidate(x)); the upstream init param dim=1 is fixed
by get_init_inputs. Guard additions vs the winner (disclosed): `not
x.is_cuda` joins the fallback condition so the eager path also serves
CPU tensors — the benchmark path (CUDA fp32 contiguous 2-D) is
untouched.

Correctness is anchored by reference.py (the upstream eager forward,
torch.cumsum dim=1), which lives OUTSIDE the modification surface: the
whitelist covers task.py only, so the anchor is immutable by G1. The
first scored candidate of the run becomes the timing baseline (executor
injects speedup 1.0).
Upstream: experiments/kernelbench_l1/kernelbench_tasks/89_cumsum.py
(batch_size=32768, input_shape=(32768,), dim=1 — single shape, ported
verbatim).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    # Handle rows beyond M? Grid is M.
    offs = tl.arange(0, BLOCK_N)
    carry = 0.0
    for start in range(0, N, BLOCK_N):
        idx = start + offs
        mask = idx < N
        x = tl.load(x_ptr + row * N + idx, mask=mask, other=0.0)
        c = tl.cumsum(x, axis=0)
        c += carry
        tl.store(out_ptr + row * N + idx, c, mask=mask)
        carry += tl.sum(x, axis=0)


def candidate(x: torch.Tensor) -> torch.Tensor:
    # dim=1 per the upstream get_init_inputs; general/odd inputs fall
    # back to the eager op exactly as the winner's forward did.
    if not x.is_cuda or x.dim() != 2 or not x.is_contiguous() or x.dtype != torch.float32:
        return torch.cumsum(x, dim=1)
    M, N = x.shape
    out = torch.empty_like(x)
    grid = (M,)
    BLOCK_N = 1024  # or 2048 (winner's comment, kept verbatim)
    _cumsum_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N, num_warps=8)
    return out
