import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x * (x.shape[1] / x.abs().sum(dim=1, keepdim=True))
