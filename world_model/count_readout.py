"""Diagnostic instantaneous-count readout;input is normalized dual-view DINO768."""
import torch
from torch import nn


class CountReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(768,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,5))
        self.register_buffer('values',torch.arange(5,dtype=torch.float32))

    def forward(self,z):return self.network(z)

    def expected_count(self,z):return self(z).softmax(-1)@self.values


def load(path,device='cuda'):
    blob=torch.load(path,map_location='cpu',weights_only=False)
    model=CountReadout();model.load_state_dict(blob['state_dict'],strict=True)
    return model.to(device).eval().requires_grad_(False),blob
