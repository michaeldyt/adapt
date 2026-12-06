"""Joint-prediction checkpoint shell used by the shared historical policy registry.

The historical packaging and convergence studies are not needed to load a model.
"""
import torch
from torch import nn


class JointMotionModel(nn.Module):
    def __init__(self, points):
        super().__init__()
        width = 3 * points
        self.network = nn.Sequential(nn.Linear(284, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, width))
        for name, size in [('input', 284), ('target', width)]:
            self.register_buffer(name + '_mean', torch.zeros(size))
            self.register_buffer(name + '_scale', torch.ones(size))

    def forward(self, x249, command39):
        inputs = torch.cat((x249[..., :245], command39), -1)
        return self.network((inputs - self.input_mean) / self.input_scale) * self.target_scale + self.target_mean


class JointReadout(JointMotionModel):
    def __init__(self):
        super().__init__(16)
        self.register_buffer('axes', torch.eye(3, 48))
        self.register_buffer('pc_scale', torch.ones(3))

    def features(self, raw):
        observed = raw[..., :245]
        nominal = torch.cat((raw[..., :243], torch.zeros_like(raw[..., 243:245])), dim=-1)
        pair = torch.stack((observed, nominal), dim=-2)
        measured = self(pair, torch.zeros_like(pair[..., :39]))
        actual = measured[..., 0, :]
        difference = actual - measured[..., 1, :]
        return torch.cat((actual @ self.axes.T / self.pc_scale, difference @ self.axes.T / self.pc_scale), dim=-1)
