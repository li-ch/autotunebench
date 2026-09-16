"""kb_frontier_92_cumsum_exclusive (P2 frontier ladder, rank 2): the seed
is the KernelBench L1 pass@1 winner's forward, verbatim logic (Triton
exclusive-cumsum kernel over the last dim with an eager fallback) — from
experiments/kernelbench_l1/candidates/92_cumsum_exclusive.py (3.32x, p50
39.3487 ms on GB10). Flattened from nn.Module (dim=1 fixed by the task's
get_init_inputs) to the harness's callable contract (candidate(x)); the
math and the kernel are untouched. Correctness is anchored by
reference.py (the upstream eager forward), which lives OUTSIDE the
modification surface: the whitelist covers task.py only, so the anchor is
immutable by G1. The first scored candidate of the run becomes the timing
baseline (executor injects speedup 1.0).
Upstream: experiments/kernelbench_l1/kernelbench_tasks/92_cumsum_exclusive.py
(batch_size=32768, input_shape=(32768,), dim=1 — single shape, ported
verbatim).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _exclusive_cumsum_last_dim_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_start = row * N
    running_sum = 0.0
    for col_offset in range(0, N, BLOCK_SIZE):
        cols = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0)
        inclusive = tl.cumsum(x, axis=0)
        exclusive = inclusive - x
        res = exclusive + running_sum
        tl.store(out_ptr + row_start + cols, res, mask=mask)
        running_sum += tl.sum(x, axis=0)


def candidate(x: torch.Tensor) -> torch.Tensor:
    # task dim=1 (upstream get_init_inputs); fast path = the winner's
    # condition verbatim (2-D contiguous fp32 CUDA input)
    if x.dim() == 2 and x.is_cuda and x.is_contiguous() and x.dtype == torch.float32:
        out = torch.empty_like(x)
        N = x.size(1)
        grid = (x.size(0),)
        BLOCK_SIZE = 1024
        _exclusive_cumsum_last_dim_kernel[grid](
            x, out, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=4, num_stages=3
        )
        return out
    else:
        out = torch.cumsum(x, dim=1)
        out.sub_(x)
        return out
