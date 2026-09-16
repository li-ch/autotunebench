"""kb_frontier_89_cumsum reference — NOT in the modification surface
(immutable by G1's whitelist; only experiments/kb_frontier_89_cumsum/
task.py may be diffed). The upstream eager Model.forward, verbatim
(experiments/kernelbench_l1/kernelbench_tasks/89_cumsum.py) with the
init param dim=1 fixed by get_init_inputs."""

import torch


def reference(x: torch.Tensor) -> torch.Tensor:
    return torch.cumsum(x, dim=1)
