import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if HAS_TRITON:
    @triton.jit
    def _cross_entropy_kernel(
        pred_ptr, target_ptr, loss_ptr,
        C, B,
        BLOCK: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        start_row = pid * ROWS_PER_PROG
        offs = tl.arange(0, BLOCK)
        for i in range(ROWS_PER_PROG):
            row = start_row + i
            if row < B:
                mask = offs < C
                x = tl.load(pred_ptr + row * C + offs, mask=mask, other=-float('inf'))
                m = tl.max(x, axis=0)
                e = tl.exp(x - m)
                s = tl.sum(e, axis=0)
                t = tl.load(target_ptr + row)
                t_val = tl.load(pred_ptr + row * C + t)
                loss = tl.log(s) + m - t_val
                tl.store(loss_ptr + row, loss)


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, predictions, targets):
        if not HAS_TRITON:
            return torch.nn.functional.cross_entropy(predictions, targets)

        B, C = predictions.shape
        predictions = predictions.contiguous()
        targets = targets.contiguous()

        loss_per_row = torch.empty(B, device=predictions.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(C)
        ROWS_PER_PROG = 4
        grid = (triton.cdiv(B, ROWS_PER_PROG),)

        _cross_entropy_kernel[grid](
            predictions, targets, loss_per_row,
            C, B,
            BLOCK=BLOCK,
            ROWS_PER_PROG=ROWS_PER_PROG,
            num_warps=8,
        )

        return loss_per_row.mean()
