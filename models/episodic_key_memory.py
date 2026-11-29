"""A learned binary lookup code with explicit write and revocation semantics."""

from math import log

import torch
from torch import nn
from torch.nn import functional as F


KEY_WIDTH = 6
VALUE_WIDTH = 4


class EpisodicKeyMemory(nn.Module):
    def __init__(self, bits=24):
        super().__init__()
        self.bits = bits
        self.symbol = nn.Embedding(16, 12)
        self.encoder = nn.Sequential(nn.Linear(KEY_WIDTH * 12, 80), nn.GELU(), nn.Linear(80, bits))
        self.log_scale = nn.Parameter(torch.tensor(log(10.)))
        self.rejection = nn.Parameter(torch.tensor(-.4))
        self.age_bonus = nn.Parameter(torch.tensor(.25))

    def keys(self, entries):
        soft = self.encoder(self.symbol(entries).flatten(-2)).tanh()
        hard = torch.where(soft >= 0, 1., -1.)
        return soft + (hard - soft).detach()

    def score(self, query, keys, visible):
        count = keys.shape[-2]
        similarity = torch.einsum("...d,...kd->...k", query, keys) / self.bits
        chronology = torch.linspace(0., 1., count, device=keys.device)
        score = similarity * self.log_scale.exp().clamp(1., 80.) + chronology * self.age_bonus.clamp(0., 3.)
        score = score.masked_fill(~visible, -torch.inf)
        null = self.rejection * self.log_scale.exp().clamp(1., 80.)
        return torch.cat((score, null.expand_as(score[..., :1])), dim=-1)

    def forward(self, entries, query, visible):
        return self.score(self.keys(query), self.keys(entries), visible)


def train_loss(model, entries, query, visible, target):
    keys = model.keys(entries)
    query_keys = model.keys(query)
    logits = model.score(query_keys, keys, visible)
    balance = keys.flatten(0, 1).mean(dim=0).square().mean()
    return F.cross_entropy(logits, target) + .02 * balance
