import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, A, B):
        # A: (b, i, j, l)
        # B: (l, k)
        # Output: (b, i, j, k)
        b, i, j, l = A.shape
        k = B.shape[1]
        # Flatten to 2D: (b*i*j, l) @ (l, k) -> (b*i*j, k)
        A_flat = A.reshape(-1, l)
        C_flat = torch.mm(A_flat, B)
        return C_flat.view(b, i, j, k)
