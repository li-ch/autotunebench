import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(...):
        super().__init__()
        self.conv2d = nn.Conv2d(...)
        self.forward = torch.compile(self.forward, mode="max-autotune", fullgraph=True)
