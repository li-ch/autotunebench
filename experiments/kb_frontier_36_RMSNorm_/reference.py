"""kb_frontier_36_RMSNorm_ reference — NOT in the modification surface
(immutable by G1's whitelist; only experiments/kb_frontier_36_RMSNorm_/
task.py may be diffed). The upstream eager Model.forward, verbatim
(eps=1e-5 default; experiments/kernelbench_l1/kernelbench_tasks/
36_RMSNorm_.py)."""

import torch


def reference(x: torch.Tensor) -> torch.Tensor:
    rms = torch.sqrt(torch.mean(x**2, dim=1, keepdim=True) + 1e-5)
    return x / rms
