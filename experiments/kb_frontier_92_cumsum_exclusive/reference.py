"""kb_frontier_92_cumsum_exclusive reference — NOT in the modification
surface (immutable by G1's whitelist; only
experiments/kb_frontier_92_cumsum_exclusive/task.py may be diffed). The
upstream eager Model.forward, verbatim (dim=1 fixed by the task's
get_init_inputs; experiments/kernelbench_l1/kernelbench_tasks/
92_cumsum_exclusive.py)."""

import torch


def reference(x: torch.Tensor) -> torch.Tensor:
    cumsum = torch.cumsum(x.narrow(dim=1, start=0, length=x.size(1) - 1), dim=1)
    return torch.cat((torch.zeros_like(x.select(1, 0).unsqueeze(1)), cumsum), dim=1)
