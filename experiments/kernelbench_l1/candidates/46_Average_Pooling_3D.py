import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        if stride is None:
            stride = kernel_size
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # Specialize for 3,2,1
        if kernel_size == 3 and stride == 2 and padding == 1:
            # Use Conv3d with groups
            self.weight = nn.Parameter(torch.ones(1, 1, 3, 3, 3) / 27, requires_grad=False)
            self.conv = nn.Conv3d(32, 32, 3, stride=2, padding=1, groups=32, bias=False)
            # But we need to set the weight to 1/27. However, in_channels=32, out_channels=32, groups=32 means each group has 1 input and 1 output channel. The weight shape for Conv3d with groups is (out_channels, in_channels//groups, kD, kH, kW) = (32, 1, 3, 3, 3). So we need to create a weight of shape (32,1,3,3,3) filled with 1/27. We can do that.
