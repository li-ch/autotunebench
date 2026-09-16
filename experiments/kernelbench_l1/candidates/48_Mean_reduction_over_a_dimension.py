import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _mean_dim1_kernel(
    x_ptr, out_ptr,
    B, N, M,
    stride_xb, stride_xn, stride_xm,
    stride_ob, stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m_blocks = tl.cdiv(M, BLOCK_M)
    b = pid // num_m_blocks
    m_block = pid % num_m_blocks
    m_offs = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = m_offs < M

    x_base = x_ptr + b * stride_xb
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        mask_n = n_offs < N
        mask = mask_n[:, None] & mask_m[None, :]
        x_ptrs = x_base + n_offs[:, None] * stride_xn + m_offs[None, :] * stride_xm
        x_block = tl.load(x_ptrs, mask=mask, other=0.0)
        acc += tl.sum(x_block, axis=0)

    result = acc / N
    out_ptrs = out_ptr + b * stride_ob + m_offs * stride_om
    tl.store(out_ptrs, result, mask=mask_m)

class Model(nn.Module):
    def __init__(self, dim: int):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim != 1 or x.dim() != 3 or not x.is_cuda or x.dtype != torch.float32:
            return torch.mean(x, dim=self.dim)
        
        x = x.contiguous()
        B, N, M = x.shape
        out = torch.empty((B, M), device=x.device, dtype=x.dtype)
        
        BLOCK_M = 128
        BLOCK_N = 8
        num_m_blocks = triton.cdiv(M, BLOCK_M)
        grid = (B * num_m_blocks,)
        
        _mean_dim1_kernel[grid](
            x, out,
            B, N, M,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
