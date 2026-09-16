import torch
import torch.nn as nn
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

class Model(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # Ensure dim is 1 as per task, but we can support general dim?
        # The reference uses dim=1. The init signature takes dim.
        # For general dim, we could fallback to torch.cumsum if dim != 1.
        # But task is specific: dim=1, shape (32768, 32768).
        if self.dim != 1 or x.dim() != 2 or not x.is_contiguous() or x.dtype != torch.float32:
            return torch.cumsum(x, dim=self.dim)
        M, N = x.shape
        out = torch.empty_like(x)
        grid = (M,)
        BLOCK_N = 1024  # or 2048
        _cumsum_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N, num_warps=8)
        return out
