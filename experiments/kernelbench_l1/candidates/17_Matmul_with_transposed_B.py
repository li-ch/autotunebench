import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        # Cast to bfloat16 for speed, matmul, cast back to float32
        A_bf16 = A.to(torch.bfloat16)
        B_bf16 = B.to(torch.bfloat16)
        C = torch.matmul(A_bf16, B_bf16.transpose(-2, -1))
        return C.to(torch.float32)
