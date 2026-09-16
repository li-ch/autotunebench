import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        torch.backends.cudnn.benchmark = True
        self._compiled_forward = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._compiled_forward is None:
            self._compiled_forward = torch.compile(self.conv2d)
        return self._compiled_forward(x)
