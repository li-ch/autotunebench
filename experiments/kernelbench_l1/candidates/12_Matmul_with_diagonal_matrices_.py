import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.forward = torch.compile(self.forward, mode="max-autotune")
    def forward(self, A, B):
        return A.unsqueeze(1) * B
