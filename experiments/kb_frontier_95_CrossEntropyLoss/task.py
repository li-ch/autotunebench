"""kb_frontier_95_CrossEntropyLoss (P2 frontier ladder, rank 5): the seed
is the KernelBench L1 pass@1 winner's forward, verbatim logic (fused
Triton cross-entropy kernel: per-row max/exp/sum, log-sum-exp trick,
ROWS_PER_PROG=4) — from
experiments/kernelbench_l1/candidates/95_CrossEntropyLoss.py (2.12x, p50
2.362 ms on GB10). Flattened from nn.Module to the harness's callable
contract (candidate(x)); the kernel is untouched.

The upstream task takes TWO inputs (predictions, targets int64); the C3
harness passes a single tensor, so the targets are materialized
deterministically inside this wrapper — a CPU generator with fixed seed
0, drawn independently of x — and the IDENTICAL derivation lives in
reference.py. Because reference.py is outside the whitelist (immutable
by G1), any proposal that alters this file's derivation produces a
different target set than the anchor and fails correctness; the anchor
cannot be gamed from task.py.

Upstream: experiments/kernelbench_l1/kernelbench_tasks/
95_CrossEntropyLoss.py (batch_size=32768, num_classes=4096 — single
shape, ported verbatim).
"""

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _cross_entropy_kernel(
        pred_ptr,
        target_ptr,
        loss_ptr,
        C,
        B,
        BLOCK: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        start_row = pid * ROWS_PER_PROG
        offs = tl.arange(0, BLOCK)
        for i in range(ROWS_PER_PROG):
            row = start_row + i
            if row < B:
                mask = offs < C
                x = tl.load(pred_ptr + row * C + offs, mask=mask, other=-float("inf"))
                m = tl.max(x, axis=0)
                e = tl.exp(x - m)
                s = tl.sum(e, axis=0)
                t = tl.load(target_ptr + row)
                t_val = tl.load(pred_ptr + row * C + t)
                loss = tl.log(s) + m - t_val
                tl.store(loss_ptr + row, loss)


def _targets_for(x: torch.Tensor) -> torch.Tensor:
    """Deterministic targets: fixed-seed CPU generator, moved to x's
    device, CACHED per (B, C, device) so the timed region measures the
    kernel, not input materialization (the first call — warmup — pays;
    do_bench warmup=25 empties the cost before the timed window; x itself
    is likewise reused across reps by the harness). Duplicated verbatim
    in reference.py (the immutable anchor)."""
    key = (x.shape[0], x.shape[1], x.device.index)
    t = _TARGETS_CACHE.get(key)
    if t is None:
        g = torch.Generator(device="cpu")
        g.manual_seed(0)
        t = torch.randint(0, key[1], (key[0],), generator=g).to(x.device)
        _TARGETS_CACHE[key] = t
    return t


_TARGETS_CACHE: dict = {}


def candidate(x: torch.Tensor) -> torch.Tensor:
    if not HAS_TRITON:
        return torch.nn.functional.cross_entropy(x, _targets_for(x))

    B, C = x.shape
    x = x.contiguous()
    targets = _targets_for(x).contiguous()

    loss_per_row = torch.empty(B, device=x.device, dtype=torch.float32)
    BLOCK = triton.next_power_of_2(C)
    ROWS_PER_PROG = 4
    grid = (triton.cdiv(B, ROWS_PER_PROG),)

    _cross_entropy_kernel[grid](
        x,
        targets,
        loss_per_row,
        C,
        B,
        BLOCK=BLOCK,
        ROWS_PER_PROG=ROWS_PER_PROG,
        num_warps=8,
    )

    return loss_per_row.mean()
