import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        # Convert weight to channels_last_3d for faster conv
        self.conv3d = self.conv3d.to(memory_format=torch.channels_last_3d)
        # Save stride, padding, dilation, groups for direct F.conv3d call if needed
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x):
        x = x.to(memory_format=torch.channels_last_3d)
        return self.conv3d(x)
