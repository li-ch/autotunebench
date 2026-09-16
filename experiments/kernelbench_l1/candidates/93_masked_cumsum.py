import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def masked_cumsum_kernel(x_ptr, mask_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * N
    mask_row = mask_ptr + row * N
    out_row = out_ptr + row * N
    carry = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask_offs = offs < N
        x = tl.load(x_row + offs, mask=mask_offs, other=0.0)
        m = tl.load(mask_row + offs, mask=mask_offs, other=0)
        val = tl.where(m != 0, x, 0.0)
        cum = tl.cumsum(val, axis=0) + carry
        tl.store(out_row + offs, cum, mask=mask_offs)
        carry += tl.sum(val, axis=0)

class Model(nn.Module):
    def __init__(self, dim):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x, mask):
        if self.dim != -1 and self.dim != x.ndim - 1:
            return torch.cumsum(x * mask, dim=self.dim)
        if not x.is_contiguous():
            x = x.contiguous()
        if not mask.is_contiguous():
            mask = mask.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        num_rows = x.numel() // N
        BLOCK = 1024
        grid = (num_rows,)
        masked_cumsum_kernel[grid](x, mask, out, N, BLOCK=BLOCK, num_warps=4)
        return out
