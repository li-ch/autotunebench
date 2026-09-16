import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if HAS_TRITON:
    @triton.jit
    def log_softmax_kernel(x_ptr, y_ptr, n_cols, stride_row, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        sum_exp = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, n_cols, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + row * stride_row + offs)
            sum_exp += tl.exp(x)
        total = tl.sum(sum_exp, axis=0)
        log_sum_exp = tl.log(total)
        for start in range(0, n_cols, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + row * stride_row + offs)
            y = x - log_sum_exp
            tl.store(y_ptr + row * stride_row + offs, y)

class Model(nn.Module):
    def __init__(self, dim: int = 1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and x.dim() == 2 and self.dim == 1 and x.stride(1) == 1:
            n_rows, n_cols = x.shape
            if n_cols % 4096 == 0:
                y = torch.empty_like(x)
                grid = (n_rows,)
                log_softmax_kernel[grid](x, y, n_cols, x.stride(0), BLOCK=4096, num_warps=8)
                return y
        return torch.log_softmax(x, dim=self.dim)
