"""kb_frontier_97_ScaledDotProductAttention (P2 frontier ladder, rank 6 —
the saturation probe): the seed is the KernelBench L1 pass@1 winner's
forward, verbatim logic (`F.scaled_dot_product_attention(Q, K, V)`) —
from experiments/kernelbench_l1/candidates/97_ScaledDotProductAttention.py
(1.0135x, p50 92.5492 ms on GB10; the "winner" and the upstream eager
forward are the same fused op, which is exactly what makes this the
saturation probe). Flattened to the harness's single-tensor contract.

The upstream task takes THREE inputs (Q, K, V); the C3 harness passes a
single tensor, so Q = x (the harness input) and K, V are materialized
deterministically inside this wrapper — CPU generators with fixed seeds
101 / 202, drawn independently of x — and the IDENTICAL derivation lives
in reference.py (the rank-5 two-input precedent, extended to three).
Because reference.py is outside the whitelist (immutable by G1), any
proposal that alters this file's derivation produces different K/V than
the anchor and fails correctness; the anchor cannot be gamed from
task.py. K/V are CACHED per (shape, device) so the timed region measures
the attention op, not input materialization (warmup populates the cache;
x itself is likewise reused across reps by the harness).

Upstream: experiments/kernelbench_l1/kernelbench_tasks/
97_ScaledDotProductAttention.py (batch_size=32, num_heads=32,
sequence_length=512, embedding_dimension=1024 — single shape, ported
verbatim).
"""

import torch
import torch.nn.functional as F


def _kv_for(q: torch.Tensor):
    """Deterministic K, V: fixed-seed CPU generators, moved to q's
    device, CACHED per (shape, device) so the timed region measures the
    kernel only. Duplicated verbatim in reference.py (the immutable
    anchor) — see the docstring there."""
    key = (tuple(q.shape), q.device.index)
    kv = _KV_CACHE.get(key)
    if kv is None:
        g_k = torch.Generator(device="cpu")
        g_k.manual_seed(101)
        k = torch.rand(q.shape, generator=g_k).to(q.device)
        g_v = torch.Generator(device="cpu")
        g_v.manual_seed(202)
        v = torch.rand(q.shape, generator=g_v).to(q.device)
        kv = (k, v)
        _KV_CACHE[key] = kv
    return kv


_KV_CACHE: dict = {}


def candidate(q: torch.Tensor) -> torch.Tensor:
    k, v = _kv_for(q)
    return F.scaled_dot_product_attention(q, k, v)
