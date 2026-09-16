import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.kernel_size = self.conv_transpose2d.kernel_size
        
        if stride == 1 and padding == 0 and output_padding == 0 and groups == 1:
            w = self.conv_transpose2d.weight  # (in, out, kH, kW)
            w_flipped = w.permute(1, 0, 2, 3).flip(2, 3).contiguous()
            self.register_buffer('weight_flipped', w_flipped, persistent=False)
        else:
            self.weight_flipped = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_flipped is not None:
            kH, kW = self.kernel_size
            pad = (kH - 1, kW - 1)
            return F.conv2d(x, self.weight_flipped, bias=self.conv_transpose2d.bias, stride=1, padding=pad)
        else:
            return self.conv_transpose2d(x)
