import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self._compiled_forward = None
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            # Use channels_last for better conv performance on CUDA
            x = x.contiguous(memory_format=torch.channels_last)
        if self._compiled_forward is None:
            # Compile the eager forward implementation on first use
            self._compiled_forward = torch.compile(self._forward_impl, mode="max-autotune", fullgraph=True)
        return self._compiled_forward(x)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.conv2d.weight, self.conv2d.bias, self.stride, self.padding, self.dilation, self.groups)
