"""A small metric trained to distinguish senses of the same word."""

import torch


class ConceptMetric(torch.nn.Module):
    def __init__(self, width, projection=192):
        super().__init__()
        self.linear = torch.nn.Linear(width, projection, bias=False)
        self.center = torch.nn.LayerNorm(projection)

    def forward(self, values):
        return torch.nn.functional.normalize(self.center(self.linear(values)), dim=-1)

    def loss(self, left, right, same):
        # Unit-normalized vectors give the same scale to every concept.
        similarity = (self(left) * self(right)).sum(dim=-1)
        return torch.nn.functional.binary_cross_entropy_with_logits(12 * (similarity - .4), same)
