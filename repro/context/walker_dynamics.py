"""One-decision Walker displacement model. No environment or trainer dependency."""
import torch
from torch import nn


# WalkerAgent.Initialize / CollectObservationBodyPart order, not actuator order.
PARTS = ('hips', 'chest', 'spine', 'head', 'thighL', 'shinL', 'footL', 'thighR',
         'shinR', 'footR', 'armL', 'forearmL', 'handL', 'armR', 'forearmR', 'handR')


def _position_indices():
    indices, offset = [], 18  # Task and whole-body observations precede body parts.
    for part in PARTS:
        if part != 'hips':
            indices.extend(range(offset + 7, offset + 10))
        offset += 10 if part in ('hips', 'handL', 'handR') else 15
    assert offset == 243 and len(indices) == 45
    return tuple(indices)


POSITION_INDICES = _position_indices()


class MotionModel(nn.Module):
    """Predict 15 hip-relative XYZ displacement vectors (metres, successive cube frames).

    All statistics are buffers fitted once on supervised training rows. The last
    four Unity context slots are padding; neither this model nor its control
    features use them. A zero actuator request is *not* zero joint torque.
    """
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(284, 128), nn.ELU(), nn.Linear(128, 128),
                                     nn.ELU(), nn.Linear(128, 45))
        self.register_buffer('input_mean', torch.zeros(284))
        self.register_buffer('input_scale', torch.ones(284))
        self.register_buffer('target_mean', torch.zeros(45))
        self.register_buffer('target_scale', torch.ones(45))
        self.register_buffer('axes', torch.eye(3, 45))
        self.register_buffer('pc_scale', torch.ones(3))

    def _predict(self, inputs):
        return self.network((inputs - self.input_mean) / self.input_scale) * self.target_scale + self.target_mean

    def forward(self, x249, action39):
        """Use the *executed* normalized action in [-1,1], not the Gaussian sample."""
        return self._predict(torch.cat((x249[..., :245], action39), dim=-1))

    def features(self, x249):
        """Query the same current state/zero action at observed and nominal terrain."""
        action = torch.zeros_like(x249[..., :39])
        actual = torch.cat((x249[..., :245], action), dim=-1)
        nominal = torch.cat((x249[..., :243], torch.zeros_like(x249[..., 243:245]), action), dim=-1)
        pair = self._predict(torch.stack((actual, nominal), dim=-2))
        delta = pair[..., 0, :]
        # Axes fitted on centered targets; project raw metre vectors here (no centering).
        return torch.cat((delta @ self.axes.T / self.pc_scale,
                          (delta - pair[..., 1, :]) @ self.axes.T / self.pc_scale), dim=-1)
