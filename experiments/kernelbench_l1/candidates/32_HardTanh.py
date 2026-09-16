import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _hardtanh_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, eviction_policy='evict_first', cache_modifier='.cs')
    y = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(y_ptr + offsets, y, mask=mask, eviction_policy='evict_first', cache_modifier='.cs')

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return y
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _hardtanh_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=8)
        return y
