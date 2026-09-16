import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel_nomask(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets, eviction_policy='evict_first')
    out = 1.0 / (1.0 + tl.exp(-x))
    tl.store(out_ptr + offsets, out, eviction_policy='evict_first')

@triton.jit
def sigmoid_kernel_mask(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, eviction_policy='evict_first')
    out = 1.0 / (1.0 + tl.exp(-x))
    tl.store(out_ptr + offsets, out, mask=mask, eviction_policy='evict_first')

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or not x.is_contiguous():
            return torch.sigmoid(x)
        n = x.numel()
        out = torch.empty_like(x)
        # Specialize for the exact size from the task: 4096 * 393216
        if n == 4096 * 393216:
            BLOCK_SIZE = 2048
            grid = (n // BLOCK_SIZE,)
            sigmoid_kernel_nomask[grid](x, out, BLOCK_SIZE=BLOCK_SIZE, num_warps=8)
        else:
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            sigmoid_kernel_mask[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
        return out
