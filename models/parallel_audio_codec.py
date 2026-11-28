"""Block-local quantized speech representation trained on PCM."""

from math import pi
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "pbslm.parallel_audio_codec.v1"
SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class AudioConfig:
    samples: int = 320
    spectral_bins: int = 160
    code_width: int = 48
    levels: int = 16
    width: int = 256

    def __post_init__(self):
        if not 1 <= self.code_width <= self.spectral_bins <= self.samples:
            raise ValueError("invalid audio transform dimensions")
        if self.levels < 3 or self.levels > 256:
            raise ValueError("audio scalar quantization must fit one byte")
        if self.width < 1:
            raise ValueError("audio codec width must be positive")


def inverse_levels(codes, levels):
    return 2 * codes.float() / (levels - 1) - 1


def quantize(x, levels):
    codes = ((x + 1) * (levels - 1) / 2).round().clamp(0, levels - 1)
    exact = inverse_levels(codes, levels)
    return codes.to(torch.uint8), x + (exact - x).detach()


class SpeechBlockCodec(nn.Module):
    """Encode 20 ms frames without requesting any future frames."""

    def __init__(self, config=AudioConfig()):
        super().__init__()
        self.config = config
        time = (torch.arange(config.samples, dtype=torch.float32) + .5) / config.samples
        frequencies = torch.arange(config.spectral_bins, dtype=torch.float32)
        matrix = torch.cos(pi * frequencies[:, None] * time)
        matrix[0] /= 2 ** .5
        self.register_buffer("basis", matrix * (2 / config.samples) ** .5)
        self.encoder = nn.Sequential(
            nn.Linear(config.spectral_bins, config.width), nn.SiLU(),
            nn.Linear(config.width, config.code_width),
        )
        self.decoder = nn.Sequential(
            nn.Linear(config.code_width, config.width), nn.SiLU(),
            nn.Linear(config.width, config.spectral_bins),
        )

    def frame(self, waveform):
        return waveform.reshape(*waveform.shape[:-1], -1, self.config.samples)

    def transform(self, blocks):
        energy = blocks.float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
        log_gain = energy.log().clamp(-9., 0.)
        gain_codes = ((log_gain + 9) * (255 / 9)).round().to(torch.uint8)
        gain = (gain_codes.float() * (9 / 255) - 9.).exp()
        coeff = (blocks / gain) @ self.basis.T / self.config.samples ** .5
        return coeff, gain_codes, gain

    def encode(self, blocks):
        coeff, gains, _ = self.transform(blocks)
        codes, _ = quantize(self.encoder(coeff).tanh(), self.config.levels)
        return codes, gains

    def decode(self, codes, gains):
        value = inverse_levels(codes, self.config.levels)
        levels = (gains.float() * (9 / 255) - 9.).exp()
        return self._decode(value, levels)

    def _decode(self, value, gain):
        coeff = self.decoder(value)
        return (coeff @ self.basis * (self.config.samples ** .5) * gain).clamp(-1, 1)

    def forward(self, blocks):
        coeff, gain_codes, gain = self.transform(blocks)
        codes, projected = quantize(self.encoder(coeff).tanh(), self.config.levels)
        return self._decode(projected, gain), codes, gain_codes

    def spectral_baseline(self, blocks):
        coeff, _, gain = self.transform(blocks)
        coeff = coeff[..., :self.config.code_width]
        _, reconstructed = quantize(coeff.clamp(-1, 1), self.config.levels)
        basis = self.basis[:self.config.code_width]
        return (reconstructed @ basis * (self.config.samples ** .5) * gain).clamp(-1, 1)
