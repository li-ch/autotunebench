import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _rmsnorm_kernel(
    x_ptr, y_ptr, M, eps,
    stride_n, stride_c, stride_m,
    C: tl.constexpr, C_POW2: tl.constexpr, BLOCK_M: tl.constexpr
):
    pid_m = tl.program_id(0)
    n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, C_POW2)
    mask_m = offs_m < M
    mask_c = offs_c < C
    mask = mask_c[:, None] & mask_m[None, :]
    x_offsets = n * stride_n + offs_c[:, None] * stride_c + offs_m[None, :] * stride_m
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
    x_sq = x * x
    sum_sq = tl.sum(x_sq, axis=0)
    mean_sq = sum_sq / C
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    y = x * rstd[None, :]
    tl.store(y_ptr + x_offsets, y, mask=mask)

class Model(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super(Model, self).__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda:
            rms = torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.eps)
            return x / rms

        if not x.is_contiguous():
            x = x.contiguous()

        N, C = x.shape[0], x.shape[1]
        M = x.numel() // (N * C)
        x_flat = x.view(N, C, M)
        y_flat = torch.empty_like(x_flat)

        C_POW2 = triton.next_power_of_2(C)
        BLOCK_M = 128
        grid = (triton.cdiv(M, BLOCK_M), N)
        _rmsnorm_kernel[grid](
            x_flat, y_flat, M, self.eps,
            x_flat.stride(0), x_flat.stride(1), x_flat.stride(2),
            C=C, C_POW2=C_POW2, BLOCK_M=BLOCK_M,
            num_warps=8
        )
        return y_flat.view_as(x)
