"""kb_frontier_25_Swish reference — NOT in the modification surface
(immutable by G1's whitelist; only experiments/kb_frontier_25_Swish/
task.py may be diffed). The upstream eager Model.forward, verbatim
(experiments/kernelbench_l1/kernelbench_tasks/25_Swish.py)."""

import torch


def reference(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)
