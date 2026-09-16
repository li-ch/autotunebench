import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def argmin_dim1_kernel(x_ptr, out_ptr, B, N, M, BLOCK_M: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = m_offsets < M
    min_vals = tl.full((BLOCK_M,), float('inf'), dtype=tl.float32)
    min_inds = tl.zeros((BLOCK_M,), dtype=tl.int32)
    base_ptr = x_ptr + pid_b * N * M
    for n in range(0, N):
        ptrs = base_ptr + n * M + m_offsets
        vals = tl.load(ptrs, mask=mask_m, other=float('inf'))
        is_less = vals < min_vals
        min_vals = tl.where(is_less, vals, min_vals)
        min_inds = tl.where(is_less, n, min_inds)
    out_ptrs = out_ptr + pid_b * M + m_offsets
    tl.store(out_ptrs, min_inds, mask=mask_m)

class Model(nn.Module):
    def __init__(self, dim: int):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim == 1 and x.is_cuda and x.dim() == 3:
            x = x.contiguous()
            B, N, M = x.shape
            out = torch.empty((B, M), dtype=torch.int64, device=x.device)
            BLOCK_M = 256
            grid = (B, triton.cdiv(M, BLOCK_M))
            argmin_dim1_kernel[grid](x, out, B, N, M, BLOCK_M=BLOCK_M)
            return out
        else:
            return torch.argmin(x, dim=self.dim)
