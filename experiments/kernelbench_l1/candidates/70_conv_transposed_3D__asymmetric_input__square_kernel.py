import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), 
                                                stride=stride, padding=padding, output_padding=output_padding, 
                                                dilation=dilation, groups=groups, bias=bias)
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fast path for stride=1, padding=0, output_padding=0, dilation=1, groups=1
        if self.stride == 1 and self.padding == 0 and self.output_padding == 0 and self.dilation == 1 and self.groups == 1:
            w = self.conv_transpose3d.weight
            # Original weight: (in_channels, out_channels, k, k, k)
            # For conv3d: (out_channels, in_channels, k, k, k) with spatial dims flipped
            w = w.permute(1, 0, 2, 3, 4).flip(2, 3, 4)
            return F.conv3d(x, w, self.conv_transpose3d.bias, stride=1, padding=self.kernel_size-1)
        else:
            return self.conv_transpose3d(x)
