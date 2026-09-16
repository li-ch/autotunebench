import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(...):
        super().__init__()
        self.conv2d = nn.Conv2d(...)
        self._forward = torch.compile(self._forward_impl, mode="max-autotune", fullgraph=True)

    def _forward_impl(self, x):
        return self.conv2d(x)

    def forward(self, x):
        return self._forward(x)
