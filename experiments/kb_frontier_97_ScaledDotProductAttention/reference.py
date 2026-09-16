"""kb_frontier_97_ScaledDotProductAttention reference — NOT in the
modification surface (immutable by G1's whitelist; only
experiments/kb_frontier_97_ScaledDotProductAttention/task.py may be
diffed). The upstream eager Model.forward, verbatim
(experiments/kernelbench_l1/kernelbench_tasks/
97_ScaledDotProductAttention.py): `F.scaled_dot_product_attention(Q, K,
V)` — with K, V materialized by the SAME fixed-seed CPU-generator
derivation used in task.py (seeds 101/202, cached per shape+device; see
task.py docstring — the identical rule here is what pins the anchor)."""

import torch
import torch.nn.functional as F


def _kv_for(q: torch.Tensor):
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


def reference(q: torch.Tensor) -> torch.Tensor:
    k, v = _kv_for(q)
    return F.scaled_dot_product_attention(q, k, v)
