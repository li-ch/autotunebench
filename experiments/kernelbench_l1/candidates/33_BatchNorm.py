import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, num_features: int):
        super(Model, self).__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)
        self.forward = torch.compile(self.forward, mode="max-autotune")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            N, C, H, W = x.shape
            x_flat = x.view(N, C, H * W)
            sum_x = x_flat.sum(dim=(0, 2))
            sum_x2 = (x_flat * x_flat).sum(dim=(0, 2))
            count = N * H * W
            mean = sum_x / count
            var = sum_x2 / count - mean * mean
            inv_std = torch.rsqrt(var + self.bn.eps)
            if self.bn.affine:
                scale = self.bn.weight * inv_std
                shift = self.bn.bias - mean * scale
            else:
                scale = inv_std
                shift = -mean * scale
            return x * scale[None, :, None, None] + shift[None, :, None, None]
        else:
            return self.bn(x)
