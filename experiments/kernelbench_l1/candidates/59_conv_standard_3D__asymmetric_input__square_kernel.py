import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        # Store parameters for easy access
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W, D = x.shape
        p = self.padding
        s = self.stride
        
        # Pad depth dimension if necessary
        if p > 0:
            x = F.pad(x, (p, p))
            D_padded = D + 2 * p
        else:
            D_padded = D
            
        # Apply stride on depth dimension
        if s > 1:
            x = x[..., ::s]
            
        Dout = x.shape[-1]  # This is Dout after slicing
        
        # Permute to (B, Dout, C, H, W)
        x = x.permute(0, 4, 1, 2, 3)
        # Reshape to (B*Dout, C, H, W)
        x = x.reshape(B * Dout, C, H, W)
        
        # Get weight and bias
        weight = self.conv3d.weight.squeeze(-1)
        bias = self.conv3d.bias
        
        # Apply 2D convolution
        out = F.conv2d(x, weight, bias, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
        
        # out shape: (B*Dout, Cout, Hout, Wout)
        Cout = out.shape[1]
        Hout = out.shape[2]
        Wout = out.shape[3]
        
        # Reshape to (B, Dout, Cout, Hout, Wout)
        out = out.reshape(B, Dout, Cout, Hout, Wout)
        # Permute to (B, Cout, Hout, Wout, Dout)
        out = out.permute(0, 2, 3, 4, 1)
        
        return out
