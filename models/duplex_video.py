"""Trainable temporal features for short windows of native PBSLM video."""

import torch
from torch import nn


class DuplexVideoEncoder(nn.Module):
    frame_count = 8

    def __init__(self, width=128, classes=4):
        super().__init__()
        self.motion = nn.Sequential(
            nn.Conv3d(3, 24, (3, 5, 5), padding=(1, 2, 2), stride=(1, 2, 2), bias=False),
            nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv3d(24, 48, 3, padding=1, stride=(1, 2, 2), bias=False),
            nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv3d(48, 72, 3, padding=1, stride=2, bias=False),
            nn.GroupNorm(8, 72), nn.SiLU(),
            nn.AdaptiveAvgPool3d((2, 3, 3)), nn.Flatten(start_dim=1),
            nn.Linear(72 * 2 * 3 * 3, width), nn.LayerNorm(width),
        )
        self.action = nn.Linear(width, classes)

    def forward(self, images):
        gray = images.float().mean(dim=2)
        # Motion and local changes help distinguish an actor from a fixed background.
        local = gray - gray.mean(dim=1, keepdim=True)
        delta = torch.cat((torch.zeros_like(gray[:, :1]), gray.diff(dim=1)), dim=1)
        hidden = self.motion(torch.stack((gray, local, delta * 3), dim=1))
        return hidden, self.action(hidden)
