"""gelu_tune reference — NOT in the modification surface (immutable by
G1's whitelist; only experiments/gelu_tune/task.py may be diffed)."""

import torch


def reference(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(x, approximate="tanh")
