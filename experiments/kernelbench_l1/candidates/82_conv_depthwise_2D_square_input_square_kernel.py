import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False

if TRITON_AVAILABLE:
    @triton.jit
    def _depthwise_conv2d_3x3_kernel(
        x_ptr, w_ptr, out_ptr,
        B, C, H, W, OH, OW,
        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr
    ):
        pid_bc = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_w = tl.program_id(2)

        b = pid_bc // C
        c = pid_bc % C

        x_base = x_ptr + b * C * H * W + c * H * W
        out_base = out_ptr + b * C * OH * OW + c * OH * OW
        w_base = w_ptr + c * 9

        oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        oh = oh[:, None]
        ow = ow[None, :]

        mask = (oh < OH) & (ow < OW)

        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

        for i in tl.static_range(3):
            for j in tl.static_range(3):
                w_val = tl.load(w_base + i * 3 + j)
                inp = tl.load(x_base + (oh + i) * W + (ow + j), mask=mask, other=0.0)
                acc += inp * w_val

        tl.store(out_base + oh * OW + ow, acc, mask=mask)

    def _depthwise_conv2d_3x3(x, weight):
        x = x.contiguous()
        weight = weight.contiguous()
        B, C, H, W = x.shape
        OH = H - 2
        OW = W - 2
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (B * C, triton.cdiv(OH, BLOCK_H), triton.cdiv(OW, BLOCK_W))
        _depthwise_conv2d_3x3_kernel[grid](
            x, weight, out,
            B, C, H, W, OH, OW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=4
        )
        return out

class Model(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super(Model, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if TRITON_AVAILABLE and self.kernel_size == 3 and self.stride == 1 and self.padding == 0 and not self.bias:
            return _depthwise_conv2d_3x3(x, self.conv2d.weight)
        return self.conv2d(x)
