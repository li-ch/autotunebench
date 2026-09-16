import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _l2_norm_kernel(x_ptr, out_ptr, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    x_ptr += row * D
    out_ptr += row * D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for off in range(0, D, BLOCK_D):
        offsets = off + tl.arange(0, BLOCK_D)
        mask = offsets < D
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        acc += x * x
    sum_sq = tl.sum(acc, axis=0)
    inv_norm = 1.0 / tl.sqrt(sum_sq)
    for off in range(0, D, BLOCK_D):
        offsets = off + tl.arange(0, BLOCK_D)
        mask = offsets < D
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        tl.store(out_ptr + offsets, x * inv_norm, mask=mask)

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_contiguous():
            x = x.contiguous()
        out = torch.empty_like(x)
        N, D = x.shape
        grid = (N,)
        _l2_norm_kernel[grid](x, out, D, BLOCK_D=4096, num_warps=16)
        return out
