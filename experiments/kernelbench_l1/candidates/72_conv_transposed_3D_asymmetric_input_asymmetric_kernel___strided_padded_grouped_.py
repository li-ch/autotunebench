import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.compile(mode="max-autotune", fullgraph=True)
def _conv_transpose3d(x, weight, bias, stride, padding, output_padding, groups):
    return F.conv_transpose3d(x, weight, bias, stride, padding, output_padding, groups)

class Model(nn.Module):
    def __init__(self, ...):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(...)
    def forward(self, x):
        return _conv_transpose3d(x, self.conv_transpose3d.weight, self.conv_transpose3d.bias,
                                 self.conv_transpose3d.stride, self.conv_transpose3d.padding,
                                 self.conv_transpose3d.output_padding, self.conv_transpose3d.groups)
