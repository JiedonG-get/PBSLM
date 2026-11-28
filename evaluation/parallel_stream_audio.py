"""A deterministic PCM basis for native audio input and output experiments."""

from math import pi

import torch


class CosineBasis:
    def __init__(self, samples=256, bins=32, sample_rate=16_000):
        if not 1 <= bins <= samples:
            raise ValueError("expected a nonempty subset of cosine basis vectors")
        time = (torch.arange(samples, dtype=torch.float64) + .5) / samples
        frequency = torch.arange(bins, dtype=torch.float64)
        self.vectors = torch.cos(pi * frequency[:, None] * time).float()
        self.samples = samples
        self.sample_rate = sample_rate

    def encode(self, audio):
        coefficients = 2 * audio @ self.vectors.to(audio.device).T / self.samples
        coefficients[..., 0] /= 2
        return coefficients

    def decode(self, coefficients):
        return coefficients @ self.vectors.to(coefficients.device)
