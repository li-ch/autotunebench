import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self, kernel_size, stride=1, padding=0):
        super().__init__()
        self.avg_pool = nn.AvgPool1d(kernel_size, stride, padding)
        self.forward = torch.compile(self.forward, fullgraph=True, mode="max-autotune")
    def forward(self, x):
        return self.avg_pool(x)
