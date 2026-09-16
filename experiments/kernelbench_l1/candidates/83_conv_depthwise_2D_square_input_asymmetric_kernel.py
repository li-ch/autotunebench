import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

class Model(nn.Module):
    def __init__(self, in_channels, kernel_size, stride=1, padding=0, dilation=1, bias=False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size=(kernel_size,1), stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias
        # For fast path
        self.fast_path = (stride == 1 and padding == 0 and dilation == 1)
        # We'll use the conv2d weights directly.
    def forward(self, x):
        if self.fast_path:
            return fast_depthwise_vertical_conv(x, self.conv2d.weight, self.conv2d.bias, self.kernel_size)
        else:
            return self.conv2d(x)
