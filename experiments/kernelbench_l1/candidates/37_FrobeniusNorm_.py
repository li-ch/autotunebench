import torch
import torch.nn as nn

@torch.compile(mode="max-autotune", fullgraph=True, dynamic=False)
def _frobenius_norm_normalize(x: torch.Tensor) -> torch.Tensor:
    s = torch.sum(x * x)
    return x * torch.rsqrt(s)

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _frobenius_norm_normalize(x)
