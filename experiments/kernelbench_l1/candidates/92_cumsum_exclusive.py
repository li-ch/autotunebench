import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _exclusive_cumsum_last_dim_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_start = row * N
    running_sum = 0.0
    for col_offset in range(0, N, BLOCK_SIZE):
        cols = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0)
        inclusive = tl.cumsum(x, axis=0)
        exclusive = inclusive - x
        res = exclusive + running_sum
        tl.store(out_ptr + row_start + cols, res, mask=mask)
        running_sum += tl.sum(x, axis=0)

class Model(nn.Module):
    def __init__(self, dim):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x):
        if (self.dim == 1 and x.dim() == 2 and x.is_cuda and x.is_contiguous() 
                and x.dtype == torch.float32):
            out = torch.empty_like(x)
            N = x.size(1)
            grid = (x.size(0),)
            BLOCK_SIZE = 1024
            _exclusive_cumsum_last_dim_kernel[grid](
                x, out, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=4, num_stages=3
            )
            return out
        else:
            out = torch.cumsum(x, dim=self.dim)
            out.sub_(x)
            return out
