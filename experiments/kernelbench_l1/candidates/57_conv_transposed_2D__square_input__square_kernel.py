import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.kernel_size = kernel_size
        self.use_fast_path = (stride == 1 and padding == 0 and output_padding == 0 and groups == 1)
        if self.use_fast_path:
            # Precompute the equivalent conv2d weight
            # weight shape: (in_channels, out_channels, K, K)
            w = self.conv_transpose2d.weight
            # permute to (out_channels, in_channels, K, K) and flip spatial dims
            self.weight_reg = w.permute(1, 0, 2, 3).flip(2, 3).contiguous()
            if bias:
                self.bias_reg = self.conv_transpose2d.bias
            else:
                self.bias_reg = None
        else:
            self.weight_reg = None
            self.bias_reg = None

    def forward(self, x):
        if self.use_fast_path:
            # Equivalent to ConvTranspose2d with stride=1, padding=0, output_padding=0, groups=1
            # using conv2d with padding=K-1 and flipped kernel
            return F.conv2d(x, self.weight_reg, self.bias_reg, stride=1, padding=self.kernel_size - 1)
        else:
            return self.conv_transpose2d(x)
