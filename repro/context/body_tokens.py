"""Action-free Walker encoder: four ordered anatomical tokens of four features each."""
import torch
from torch import nn


# WalkerAgent.CollectObservations writes 18 shared channels, then bodyPartsList
# in SetupBodyPart order. Contact + velocities + relative position = 10;
# local quaternion + strength = 5 more except for hips and both hands.
# All ranges below are zero-based, half-open decision-observation coordinates.
GROUPS = (
    ('trunk', 18, 73, ('hips', 'chest', 'spine', 'head')),
    ('left_leg', 73, 118, ('thighL', 'shinL', 'footL')),
    ('right_leg', 118, 163, ('thighR', 'shinR', 'footR')),
    ('arms', 163, 243, ('armL', 'forearmL', 'handL', 'armR', 'forearmR', 'handR')),
)
SHARED_TASK = (0, 18)
SHARED_PHYSICS = (243, 250)
HIDDEN = 32
TOKEN = 4


def token_layout():
    """Serializable schema using the same intervals as the actual projections."""
    return dict(indexing='zero-based half-open', shared_task=SHARED_TASK, shared_physics=SHARED_PHYSICS,
                groups=[dict(name=name, parts=parts, local=(lo, hi), input_width=25 + hi - lo,
                             hidden_width=HIDDEN, output=(i * TOKEN, (i + 1) * TOKEN))
                        for i, (name, lo, hi, parts) in enumerate(GROUPS)])


class GroupedBodyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Linear(25 + hi - lo, HIDDEN), nn.ELU(), nn.Linear(HIDDEN, TOKEN))
            for _, lo, hi, _ in GROUPS)
        self.register_buffer('input_mean', torch.zeros(250))
        self.register_buffer('input_scale', torch.ones(250))
        self.register_buffer('latent_mean', torch.zeros(16))
        self.register_buffer('latent_scale', torch.ones(16))

    def network(self, normalized250):
        task = normalized250[..., slice(*SHARED_TASK)]
        physics = normalized250[..., slice(*SHARED_PHYSICS)]
        return torch.cat([project(torch.cat((task, normalized250[..., lo:hi], physics), dim=-1))
                          for project, (_, lo, hi, _) in zip(self.projections, GROUPS)], dim=-1)

    def features(self, raw250):
        z = self.network((raw250 - self.input_mean) / self.input_scale)
        return (z - self.latent_mean) / self.latent_scale
