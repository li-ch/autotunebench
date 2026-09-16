"""kb_frontier_95_CrossEntropyLoss reference — NOT in the modification
surface (immutable by G1's whitelist; only
experiments/kb_frontier_95_CrossEntropyLoss/task.py may be diffed). The
upstream eager Model.forward, verbatim
(experiments/kernelbench_l1/kernelbench_tasks/95_CrossEntropyLoss.py),
with the second input materialized by the SAME fixed-seed CPU-generator
derivation used in task.py (see task.py docstring — the identical rule
here is what pins the anchor)."""

import torch


def _targets_for(x: torch.Tensor) -> torch.Tensor:
    key = (x.shape[0], x.shape[1], x.device.index)
    t = _TARGETS_CACHE.get(key)
    if t is None:
        g = torch.Generator(device="cpu")
        g.manual_seed(0)
        t = torch.randint(0, key[1], (key[0],), generator=g).to(x.device)
        _TARGETS_CACHE[key] = t
    return t


_TARGETS_CACHE: dict = {}


def reference(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(x, _targets_for(x))
