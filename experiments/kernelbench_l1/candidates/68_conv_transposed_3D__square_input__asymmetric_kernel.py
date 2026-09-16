import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        torch.backends.cudnn.benchmark = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fast path: stride=1, padding=0, output_padding=0, groups=1
        # Convert transposed convolution to a regular convolution with flipped weights.
        if self.groups == 1 and self.stride == (1, 1, 1) and self.padding == (0, 0, 0) and self.output_padding == (0, 0, 0):
            w = self.conv_transpose3d.weight
            # original weight: (in_channels, out_channels, kD, kH, kW)
            # conv3d weight: (out_channels, in_channels, kD, kH, kW)
            w = w.permute(1, 0, 2, 3, 4).flip(2, 3, 4)
            kD, kH, kW = self.conv_transpose3d.kernel_size
            pad = (kD - 1, kH - 1, kW - 1)
            return F.conv3d(x, w, self.conv_transpose3d.bias, padding=pad)
        else:
            return self.conv_transpose3d(x)
