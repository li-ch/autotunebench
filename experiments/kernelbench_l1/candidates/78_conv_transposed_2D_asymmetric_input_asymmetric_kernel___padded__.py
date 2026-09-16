import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super(Model, self).__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv_transpose2d.stride == (1, 1):
            w = self.conv_transpose2d.weight
            w2 = w.permute(1, 0, 2, 3).flip(2, 3).contiguous()
            k_h, k_w = self.conv_transpose2d.kernel_size
            p_h, p_w = self.conv_transpose2d.padding
            p2 = (k_h - 1 - p_h, k_w - 1 - p_w)
            return F.conv2d(x, w2, self.conv_transpose2d.bias, stride=1, padding=p2)
        else:
            return self.conv_transpose2d(x)
