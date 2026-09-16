import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols,
    stride_x_row, stride_x_col,
    stride_out_row, stride_out_col,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row_ptr = x_ptr + row * stride_x_row
    out_row_ptr = out_ptr + row * stride_out_row
    
    m = -float('inf')
    s = 0.0
    col_offsets = tl.arange(0, BLOCK)
    for start in range(0, n_cols, BLOCK):
        mask = start + col_offsets < n_cols
        x = tl.load(x_row_ptr + (start + col_offsets) * stride_x_col, mask=mask, other=-float('inf'))
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    
    for start in range(0, n_cols, BLOCK):
        mask = start + col_offsets < n_cols
        x = tl.load(x_row_ptr + (start + col_offsets) * stride_x_col, mask=mask, other=0.0)
        out = tl.exp(x - m) / s
        tl.store(out_row_ptr + (start + col_offsets) * stride_out_col, out, mask=mask)

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or x.dim() != 2:
            return torch.softmax(x, dim=1)
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        BLOCK = 4096
        num_warps = 16
        grid = (n_rows,)
        softmax_kernel[grid](
            x, out, n_rows, n_cols,
            x.stride(0), x.stride(1),
            out.stride(0), out.stride(1),
            BLOCK=BLOCK, num_warps=num_warps
        )
        return out
