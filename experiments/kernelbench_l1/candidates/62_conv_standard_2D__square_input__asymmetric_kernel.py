import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(...):
        super().__init__()
        self.conv2d = nn.Conv2d(..., bias=bias)
        self.forward = torch.compile(self.forward_impl, mode="max-autotune")

    def forward_impl(self, x):
        return self.conv2d(x)
