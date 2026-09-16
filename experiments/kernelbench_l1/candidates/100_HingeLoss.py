import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.forward = torch.compile(self.forward, mode="max-autotune", dynamic=False)
