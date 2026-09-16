import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def maxpool1d_kernel(
    x_ptr, out_ptr,
    N, L, O,
    stride_xn, stride_xl,
    stride_on, stride_ol,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    block = tl.program_id(0)
    i0 = block * BLOCK
    offs_i = i0 + tl.arange(0, BLOCK)
    mask_i = offs_i < O
    offs_j = tl.arange(0, 8)
    # kernel_size=8, stride=1, padding=4, dilation=3
    input_idx = offs_i[:, None] - 4 + offs_j[None, :] * 3
    mask = (input_idx >= 0) & (input_idx < L) & mask_i[:, None]
    x_ptrs = x_ptr + row * stride_xn + input_idx * stride_xl
    vals = tl.load(x_ptrs, mask=mask, other=-float('inf'))
    out = tl.max(vals, axis=1)
    out_ptrs = out_ptr + row * stride_on + offs_i * stride_ol
    tl.store(out_ptrs, out, mask=mask_i)

class Model(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.maxpool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices)
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.return_indices:
            return self.maxpool(x)
        # Fast path for the specific configuration
        if (self.kernel_size == 8 and self.stride == 1 and self.padding == 4 and self.dilation == 3):
            B, C, L = x.shape
            N = B * C
            O = (L + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
            out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)
            x_flat = x.contiguous().view(N, L)
            out_flat = out.view(N, O)
            BLOCK = 256
            grid = (triton.cdiv(O, BLOCK), N)
            maxpool1d_kernel[grid](
                x_flat, out_flat,
                N, L, O,
                x_flat.stride(0), x_flat.stride(1),
                out_flat.stride(0), out_flat.stride(1),
                BLOCK=BLOCK,
            )
            return out
        else:
            return self.maxpool(x)
