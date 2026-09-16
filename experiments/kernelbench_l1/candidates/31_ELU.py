import torch
import torch.nn as nn
import torch.nn.functional as F
class Model(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.forward = torch.compile(self.forward)

    def forward(self, x):
        return F.elu(x, alpha=self.alpha)
