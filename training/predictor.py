"""Offline two-execution lookahead. The exported checkpoint contains one head per target execution."""
import torch
from torch import nn

WIDTH = 2304
EXPERTS = 128
HIDDEN = 128

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(3 * WIDTH, HIDDEN)
        self.refine = nn.Linear(HIDDEN, EXPERTS)
        self.activation = nn.SiLU()

    def forward(self, standardized):
        h = self.project(standardized)
        return h + self.refine(self.activation(h))

def restore_head(checkpoint, device):
    net = Predictor().to(device)
    net.load_state_dict(checkpoint["weights"])
    return net.eval()
