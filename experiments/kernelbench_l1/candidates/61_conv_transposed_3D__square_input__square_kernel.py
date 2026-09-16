import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(Model, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        # Enable TF32 and cuDNN benchmark for faster convolutions
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv_transpose3d
        # Fast path for stride=1 and output_padding=0 (equivalent to a padded conv3d with flipped weights)
        if conv.stride == (1, 1, 1) and conv.output_padding == (0, 0, 0):
            w = conv.weight
            G = conv.groups
            in_g = w.shape[0] // G
            out_g = w.shape[1]
            K = w.shape[2]
            # Compute or retrieve cached flipped weight
            if not hasattr(self, '_flipped_weight') or self._flipped_weight_version != w._version:
                w2 = w.reshape(G, in_g, out_g, K, K, K)
                w2 = w2.permute(0, 2, 1, 3, 4, 5)  # (G, out_g, in_g, K, K, K)
                w2 = w2.reshape(G * out_g, in_g, K, K, K)
                w2 = w2.flip(2, 3, 4)
                self._flipped_weight = w2
                self._flipped_weight_version = w._version
            else:
                w2 = self._flipped_weight
            p = conv.padding[0]
            q = K - 1 - p
            if q >= 0:
                # Convert to channels_last_3d for potentially faster cuDNN kernels
                x_cl = x.contiguous(memory_format=torch.channels_last_3d)
                return F.conv3d(x_cl, w2, bias=conv.bias, stride=1, padding=q, groups=G)
        # Fallback to original transposed convolution
        return conv(x)
