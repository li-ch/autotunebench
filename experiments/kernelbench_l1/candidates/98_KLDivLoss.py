import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return (targets * (torch.log(targets) - torch.log(predictions))).sum() / predictions.size(0)
