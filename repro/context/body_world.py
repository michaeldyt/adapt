"""One-decision motion of the pelvis and 15 true joint anchors, in route-frame metres."""
import torch
from torch import nn


class BodyWorld(nn.Module):
    """Self-contained predictor; all calibration/PCA statistics live in its state dict."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(289, 128), nn.ELU(), nn.Linear(128, 128),
                                     nn.ELU(), nn.Linear(128, 48))
        self.register_buffer('input_mean', torch.zeros(289))
        self.register_buffer('input_scale', torch.ones(289))
        self.register_buffer('target_mean', torch.zeros(48))
        self.register_buffer('target_scale', torch.ones(48))
        self.register_buffer('axes', torch.eye(3, 48))
        self.register_buffer('pc_scale', torch.ones(3))

    def forward(self, raw250, action39):
        inputs = torch.cat((raw250, action39), dim=-1)
        normalized = (inputs - self.input_mean) / self.input_scale
        return self.network(normalized) * self.target_scale + self.target_mean

    def forecasts(self, raw250):
        """Actual and actual-minus-all-nominal forecasts at a fixed state and zero command."""
        nominal = torch.cat((raw250[..., :243], torch.zeros_like(raw250[..., 243:])), dim=-1)
        pair = torch.stack((raw250, nominal), dim=-2)
        measured = self(pair, torch.zeros_like(pair[..., :39]))
        actual = measured[..., 0, :]
        return actual, actual - measured[..., 1, :]

    def features(self, raw250):
        actual, difference = self.forecasts(raw250)
        return torch.cat((actual @ self.axes.T / self.pc_scale,
                          difference @ self.axes.T / self.pc_scale), dim=-1)


class BodyContrastWorld(BodyWorld):
    """Same predictor and actual triplet; only the difference projection changes."""
    def __init__(self):
        super().__init__()
        self.register_buffer('diff_axes', torch.eye(3, 48))
        self.register_buffer('diff_scale', torch.ones(3))

    def features(self, raw250):
        actual, difference = self.forecasts(raw250)
        return torch.cat((actual @ self.axes.T / self.pc_scale,
                          difference @ self.diff_axes.T / self.diff_scale), dim=-1)
