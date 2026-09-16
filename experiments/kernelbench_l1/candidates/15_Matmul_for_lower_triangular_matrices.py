import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _tril_matmul_kernel(
    A, B, C,
    N,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    min_col = pid_n * BLOCK_N
    max_row = pid_m * BLOCK_M + BLOCK_M - 1

    if min_col > max_row:
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < N) & (offs_n[None, :] < N)
        tl.store(C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
                 tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32), mask=mask)
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    start_k = pid_n * BLOCK_N
    end_k = pid_m * BLOCK_M + BLOCK_M - 1

    for k in range(start_k, end_k + 1, BLOCK_K):
        k_offs = k + offs_k
        a_ptrs = A + offs_m[:, None] * stride_am + k_offs[None, :] * stride_ak
        a_mask = (offs_m[:, None] < N) & (k_offs[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)

        b_ptrs = B + k_offs[:, None] * stride_bk + offs_n[None, :] * stride_bn
        b_mask = (k_offs[:, None] < N) & (offs_n[None, :] < N)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        acc += tl.dot(a, b, input_precision="ieee")

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < N) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, A, B):
        N = A.shape[0]
        # Ensure inputs are contiguous for better memory access
        A = A.contiguous()
        B = B.contiguous()
        C = torch.empty_like(A)
        BLOCK_M = 128
        BLOCK_N = 128
        BLOCK_K = 64
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_matmul_kernel[grid](
            A, B, C,
            N,
            A.stride(0), A.stride(1),
            B.stride(0), B.stride(1),
            C.stride(0), C.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return C
