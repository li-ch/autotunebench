import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dw = self.depthwise.weight  # (C, 1, K, K)
        pw = self.pointwise.weight  # (O, C, 1, 1)
        # Fused weight: (O, C, K, K)
        W = pw * dw.view(1, self.in_channels, self.kernel_size, self.kernel_size)
        if self.bias:
            b_d = self.depthwise.bias  # (C,)
            b_p = self.pointwise.bias  # (O,)
            b_f = b_p + torch.matmul(pw.view(self.out_channels, self.in_channels), b_d.view(self.in_channels, 1)).view(self.out_channels)
        else:
            b_f = None
        return F.conv2d(x, W, b_f, stride=self.stride, padding=self.padding, dilation=self.dilation)
