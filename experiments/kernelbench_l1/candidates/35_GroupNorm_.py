import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.eps = 1e-5
        self._compiled_forward = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._compiled_forward is None or x.shape != self._compiled_shape:
            # compile
            ...
        return self._compiled_forward(x)
