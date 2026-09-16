"""gelu smoke task: exercises the full C3 path (correctness + do_bench).

The candidate is the tuning surface (agents modify this kernel); reference
is the trusted baseline and lives conceptually on the /eval side.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def gelu_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh approximation of gelu via core tl ops only (tl.math.tanh is gone
    # in triton 3.4): tanh(z) = 1 - 2/(exp(2z)+1), inf-safe at both tails
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    tanh = 1.0 - 2.0 / (tl.exp(2.0 * inner) + 1.0)
    y = 0.5 * x * (1.0 + tanh)
    tl.store(Y + offs, y, mask=mask)


def candidate(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    n = x.numel()
    block = 1024
    gelu_kernel[(triton.cdiv(n, block),)](x, y, n, BLOCK=block)
    return y


def reference(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(x)
