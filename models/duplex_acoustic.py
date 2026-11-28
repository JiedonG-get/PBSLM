"""The native PBSLM near-field acoustic encoder."""

import torch
from torch import nn
from torch.nn import functional as F


class DuplexAcousticEncoder(nn.Module):
    samples = 16384

    def __init__(self, features=128, classes=8):
        super().__init__()
        self.register_buffer("window", torch.hann_window(256))
        self.convolution = nn.Sequential(
            nn.Conv2d(1, 24, 5, padding=2, stride=2, bias=False), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, padding=1, stride=2, bias=False), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, padding=1, stride=2, bias=False), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 6)), nn.Flatten(start_dim=1),
            nn.Linear(64 * 6 * 6, features), nn.LayerNorm(features),
        )
        self.words = nn.Linear(features, classes)

    def forward(self, samples):
        if samples.ndim != 2 or samples.size(-1) != self.samples:
            raise ValueError(f"expected mono waveform spans of {self.samples} samples")
        padded = F.pad(samples.float(), (128, 128))
        steps = padded.unfold(-1, 256, 128) * self.window.float()
        spectrum = torch.fft.rfft(steps, dim=-1).abs().transpose(1, 2)
        amplitude = torch.log1p(6.0 * spectrum)
        features = self.convolution(amplitude.unsqueeze(1))
        return features, self.words(features)
