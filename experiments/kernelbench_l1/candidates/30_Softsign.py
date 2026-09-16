import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _softsign_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = x / (1.0 + tl.abs(x))
    tl.store(y_ptr + offs, y, mask=mask)

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or x.dtype != torch.float32:
            return x / (1 + torch.abs(x))
        if not x.is_contiguous():
            x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return y
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _softsign_kernel[grid](x, y, n, BLOCK=BLOCK, num_warps=4)
        return y
