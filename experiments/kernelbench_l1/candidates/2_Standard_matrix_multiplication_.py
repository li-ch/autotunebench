import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        torch.backends.cuda.matmul.allow_tf32 = True  # maybe not needed
    def forward(self, A, B):
        return torch.matmul(A.to(torch.bfloat16), B.to(torch.bfloat16)).to(torch.float32)
