"""Encode MID-360 distance images and masked local elevations separately."""
import torch
from torch import nn

from .php_fused_lidar import FRONT_RANGE_SHAPE, HEIGHT_SHAPE, RANGE_SIZE


class FusedLidarBackbone(nn.Module):
    def __init__(self, scandots_output_dim):
        super().__init__()
        self.range_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.ELU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ELU(),
            nn.Flatten(), nn.Linear(32 * 4 * 8, 32), nn.ELU(),
        )
        self.height_encoder = nn.Sequential(
            nn.Conv2d(2, 8, 3, 1, 1), nn.ELU(),
            nn.Conv2d(8, 16, 3, 2, 1), nn.ELU(),
            nn.Flatten(), nn.Linear(16 * 5 * 4, 32), nn.ELU(),
        )
        self.fusion = nn.Sequential(nn.Linear(64, scandots_output_dim), nn.ELU())

    def forward(self, packed):
        ranges = packed[:, :RANGE_SIZE].reshape(-1, *FRONT_RANGE_SHAPE)
        heights = packed[:, RANGE_SIZE:].reshape(-1, *HEIGHT_SHAPE)
        ranges = self.range_encoder(torch.log1p(ranges.float().clamp(0.0, 8.0)))
        elevations = self.height_encoder(heights.float())
        return self.fusion(torch.cat((ranges, elevations), dim=-1))
