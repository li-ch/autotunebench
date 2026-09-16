import torch
import torch.nn as nn
import triton
class Model(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.M = 1
        for s in normalized_shape:
            self.M *= s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (N, *normalized_shape)
        N = x.shape[0]  # assuming first dim is batch
        M = self.M
        x_flat = x.view(N, M)
        y = torch.empty_like(x_flat)
        # ensure contiguous
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        weight_flat = self.weight.view(M)
        bias_flat = self.bias.view(M)
        # choose BLOCK size
        BLOCK = 4096  # maybe tune
        num_blocks = triton.cdiv(M, BLOCK)
        # partial buffers
        sum_buf = torch.empty((N, num_blocks), device=x.device, dtype=torch.float32)
        sumsq_buf = torch.empty((N, num_blocks), device=x.device, dtype=torch.float32)
        mean = torch.empty((N,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
        
        # launch kernel 1
        grid1 = (N, num_blocks)
        _ln_partial_reduce[grid1](x_flat, sum_buf, sumsq_buf, M, BLOCK=BLOCK)
        
        # launch kernel 2
        # final reduce: need BLOCK for reduction of num_blocks
        BLOCK2 = triton.next_power_of_2(num_blocks)
        grid2 = (N,)
        _ln_final_reduce[grid2](sum_buf, sumsq_buf, mean, rstd, M, num_blocks, BLOCK=BLOCK2, eps=self.eps)
        
        # launch kernel 3
        grid3 = (N, num_blocks)
        _ln_normalize[grid3](x_flat, weight_flat, bias_flat, mean, rstd, y, M, BLOCK=BLOCK)
        
        return y.view_as(x)
