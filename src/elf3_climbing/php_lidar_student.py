"""Encode consecutive spherical range images for the upstream PHP student."""
from torch import nn
import torch

from .php_range_image import RANGE_SHAPE


class LidarBackbone(nn.Module):
    def __init__(self, scandots_output_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(RANGE_SHAPE[0], 16, 5, 2, 2), nn.ELU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ELU(),
            nn.Flatten(), nn.Linear(32 * 4 * 16, scandots_output_dim), nn.ELU(),
        )

    def forward(self, ranges):
        # Ranges in metres, zero means no return. Frames are oldest first.
        return self.encoder(torch.log1p(ranges.float().clamp(0., 70.)))
