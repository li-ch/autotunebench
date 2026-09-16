import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.forward = torch.compile(self.forward, mode="max-autotune", fullgraph=True)

    def forward(self, predictions, targets):
        return torch.nn.functional.smooth_l1_loss(predictions, targets)
