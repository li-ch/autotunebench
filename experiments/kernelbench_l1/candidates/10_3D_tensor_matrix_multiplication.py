import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        # Enable TF32 for matmul
        torch.backends.cuda.matmul.allow_tf32 = True

    def forward(self, A, B):
        N, M, K = A.shape
        L = B.shape[1]
        # Reshape to 2D, matmul, reshape back
        A_2d = A.reshape(N * M, K)
        out = torch.matmul(A_2d, B)
        return out.reshape(N, M, L)
