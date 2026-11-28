"""Trainable binary weights for facts with explicit addresses."""

import torch
from torch import nn
from torch.nn import functional as F

from evaluation.intrinsic_facts import REGIONS, VALUES


BITS = (VALUES - 1).bit_length()


def bit_targets(values):
    shifts = torch.arange(BITS, device=values.device)
    return ((values[..., None] >> shifts) & 1).float()


def codes(bits):
    shifts = torch.arange(bits.size(-1), device=bits.device)
    return (bits.long() << shifts).sum(dim=-1)


def pack_nibbles(values):
    flat = values.reshape(-1).to(torch.uint8)
    if flat.numel() % 2:
        flat = F.pad(flat, (0, 1))
    return flat[0::2] | (flat[1::2] << 4)


def read_nibbles(packed, indices):
    both = packed[indices // 2].long()
    return (both >> ((indices % 2) * 4)) & 15


class BinaryFacts(nn.Module):
    """One four-bit learned region and two four-bit learned values per address."""

    def __init__(self, sites):
        super().__init__()
        self.signs = nn.Parameter(torch.zeros(sites, 3, BITS))

    def loss(self, sites, regions, properties, values):
        region = F.binary_cross_entropy_with_logits(self.signs[sites, 0], bit_targets(regions))
        value = F.binary_cross_entropy_with_logits(self.signs[sites, properties + 1], bit_targets(values))
        return region + value

    @torch.inference_mode()
    def pack(self):
        return pack_nibbles(codes(self.signs >= 0))


def answer(packed, sites, regions, properties, size):
    valid = (sites >= 0) & (sites < size) & (properties >= 0) & (properties < 2)
    valid &= (regions >= 0) & (regions < REGIONS)
    row = sites.clamp(0, size - 1) * 3
    matches = read_nibbles(packed, row) == regions
    read = read_nibbles(packed, row + 1 + properties.clamp(0, 1))
    return torch.where(valid & matches, read, VALUES)
