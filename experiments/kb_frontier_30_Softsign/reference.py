"""kb_frontier_30_Softsign reference — NOT in the modification surface
(immutable by G1's whitelist; only experiments/kb_frontier_30_Softsign/
task.py may be diffed). The upstream eager Model.forward, verbatim
(experiments/kernelbench_l1/kernelbench_tasks/30_Softsign.py)."""

import torch


def reference(x: torch.Tensor) -> torch.Tensor:
    return x / (1 + torch.abs(x))
