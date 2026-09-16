import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = torch.compile(lambda x: torch.selu(x), mode="max-autotune")
    def forward(self,x):
        return self.f(x)
