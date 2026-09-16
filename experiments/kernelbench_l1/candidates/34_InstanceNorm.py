import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.eps = 1e-5
    def forward(self, x):
        return torch.nn.functional.instance_norm(x, eps=self.eps)
