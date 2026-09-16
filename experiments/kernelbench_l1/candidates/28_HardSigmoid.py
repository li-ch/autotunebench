import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _hardsigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.minimum(tl.maximum(x * 0.16666666666666666 + 0.5, 0.0), 1.0)
    tl.store(y_ptr + offs, y, mask=mask)

class Model(nn.Module):
    """
    Simple model that performs a HardSigmoid activation.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies HardSigmoid activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with HardSigmoid applied, same shape as input.
        """
        if x.is_cuda and x.dtype == torch.float32 and x.is_contiguous():
            y = torch.empty_like(x)
            n = x.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _hardsigmoid_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
            return y
        else:
            return torch.nn.functional.hardsigmoid(x)
