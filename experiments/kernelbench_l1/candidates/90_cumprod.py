import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def cumprod_kernel(x_ptr, y_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    running = 1.0
    for block_start in range(0, n_cols, BLOCK):
        col_offs = block_start + offs
        mask = col_offs < n_cols
        x = tl.load(x_ptr + row * n_cols + col_offs, mask=mask, other=1.0)
        y = tl.cumprod(x, 0)
        y = y * running
        tl.store(y_ptr + row * n_cols + col_offs, y, mask=mask)
        last = tl.sum(tl.where(offs == BLOCK - 1, y, 0.0))
        running = last

class Model(nn.Module):
    def __init__(self, dim):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x):
        if self.dim == 1 and x.dim() == 2 and x.is_cuda and x.dtype == torch.float32:
            x = x.contiguous()
            n_rows, n_cols = x.shape
            y = torch.empty_like(x)
            BLOCK = 4096
            grid = (n_rows,)
            cumprod_kernel[grid](x, y, n_cols, BLOCK=BLOCK, num_warps=8)
            return y
        else:
            return torch.cumprod(x, dim=self.dim)
