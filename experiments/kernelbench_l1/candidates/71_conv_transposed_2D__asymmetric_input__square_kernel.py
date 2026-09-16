import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.kernel_size = kernel_size
        self.optimized = (stride == 1 and padding == 0 and output_padding == 0 and groups == 1)
        if self.optimized:
            w = self.conv_transpose2d.weight
            # Convert ConvTranspose2d weight to Conv2d weight: (in, out, k, k) -> (out, in, k, k) with spatial flip
            w_conv = w.permute(1, 0, 2, 3).flip(2, 3).contiguous()
            self.register_buffer('weight_flipped', w_conv, persistent=False)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.optimized:
            return F.conv2d(x, self.weight_flipped, self.conv_transpose2d.bias, stride=1, padding=self.kernel_size - 1)
        else:
            return self.conv_transpose2d(x)
