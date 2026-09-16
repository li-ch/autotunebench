"""kb_frontier_41_Max_Pooling_1D reference — NOT in the modification
surface (immutable by G1's whitelist; only
experiments/kb_frontier_41_Max_Pooling_1D/task.py may be diffed). The
upstream eager Model.forward, verbatim
(experiments/kernelbench_l1/kernelbench_tasks/41_Max_Pooling_1D.py)
with the init params fixed by get_init_inputs:
kernel_size=8, stride=1, padding=4, dilation=3,
return_indices=False."""

import torch

_MAXPOOL = torch.nn.MaxPool1d(kernel_size=8, stride=1, padding=4, dilation=3, return_indices=False)


def reference(x: torch.Tensor) -> torch.Tensor:
    return _MAXPOOL(x)
