import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        # Pre-convert weights and bias to half for faster forward pass
        self.conv3d.weight.data = self.conv3d.weight.data.half()
        if self.conv3d.bias is not None:
            self.conv3d.bias.data = self.conv3d.bias.data.half()
        torch.backends.cudnn.benchmark = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convert input to half precision and channels_last_3d memory format
        x = x.to(memory_format=torch.channels_last_3d, dtype=torch.half)
        return F.conv3d(x, self.conv3d.weight, self.conv3d.bias,
                        self.conv3d.stride, self.conv3d.padding,
                        self.conv3d.dilation, self.conv3d.groups)
