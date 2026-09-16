import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        d_pos = torch.sqrt(torch.sum((anchor - positive) ** 2, dim=1))
        d_neg = torch.sqrt(torch.sum((anchor - negative) ** 2, dim=1))
        loss = torch.clamp(d_pos - d_neg + self.margin, min=0)
        return loss.mean()
