import torch
import torch.nn as nn
import triton
class Model(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim == 1 and x.is_cuda and x.dtype == torch.float32:
            x = x.contiguous()
            B, I, J = x.shape
            out = torch.empty((B, J), dtype=torch.int64, device=x.device)
            BLOCK_J = 256
            grid = (B, triton.cdiv(J, BLOCK_J))
            argmax_dim1_kernel[grid](x, out, B, I, J, x.stride(0), x.stride(1), x.stride(2), BLOCK_J=BLOCK_J)
            return out
        return torch.argmax(x, dim=self.dim)
