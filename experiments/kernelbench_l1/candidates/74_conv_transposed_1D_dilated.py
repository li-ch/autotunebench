import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1 and self.padding == 0:
            w = self.conv1d_transpose.weight  # (in_channels, out_channels, kernel_size)
            w = w.permute(1, 0, 2).flip(2)    # (out_channels, in_channels, kernel_size)
            p = (self.kernel_size - 1) * self.dilation
            return F.conv1d(x, w, bias=self.conv1d_transpose.bias, stride=1, padding=p, dilation=self.dilation)
        else:
            return self.conv1d_transpose(x)
