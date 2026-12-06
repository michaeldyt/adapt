"""Action-free body latent for PPO. Only this calibrated encoder is deployed."""
import torch
from torch import nn


class BodyLatentEncoder(nn.Module):
    def __init__(self, latent_width=16):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(250, 128), nn.ELU(), nn.Linear(128, latent_width))
        self.register_buffer('input_mean', torch.zeros(250))
        self.register_buffer('input_scale', torch.ones(250))
        self.register_buffer('latent_mean', torch.zeros(latent_width))
        self.register_buffer('latent_scale', torch.ones(latent_width))

    def features(self, raw250):
        z = self.network((raw250 - self.input_mean) / self.input_scale)
        return (z - self.latent_mean) / self.latent_scale
