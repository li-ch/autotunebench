"""gelu_tune (Phase 4, session 7): the first LLM-proposer kernel task.

The candidate starts as a deliberately naive pure-torch tanh-GELU — the
LLM proposer's job is to replace it with something faster (fused ops,
torch.compile, or a Triton kernel). Correctness is anchored by
reference.py, which lives OUTSIDE the modification surface: the
whitelist covers task.py only, so the reference is immutable by
construction (spec: reference lives on the trusted /eval side). The
first successful candidate becomes the timing baseline (executor
injects speedup 1.0), so every keep must beat the naive start.
"""

import torch


def candidate(x: torch.Tensor) -> torch.Tensor:
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(inner))
