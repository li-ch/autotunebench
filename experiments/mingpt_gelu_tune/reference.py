"""mingpt_gelu_tune reference — NOT in the modification surface (immutable
by G1's whitelist; only experiments/mingpt_gelu_tune/task.py may be
diffed). Same math as the upstream MinGPTNewGelu forward, expressed via
the plainest torch op (tanh-approximate GELU)."""

import torch


def reference(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(x, approximate="tanh")
