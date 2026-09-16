import torch
import torch.nn as nn
import torch.nn.functional as F

def _conv_forward(module, x):
    return F.conv1d(
        x,
        module.conv1d.weight,
        module.conv1d.bias,
        module.conv1d.stride,
        module.conv1d.padding,
        module.conv1d.dilation,
        module.conv1d.groups,
    )

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        torch.backends.cudnn.benchmark = True
        self._compiled_forward = torch.compile(_conv_forward, mode="max-autotune", fullgraph=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._compiled_forward(self, x)
