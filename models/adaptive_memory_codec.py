"""A causal symbol model that learns to consult a bounded, writable memory."""

from collections import deque
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


ALPHABET = 16
BOS = ALPHABET


class AdaptiveMemoryCodec(nn.Module):
    def __init__(self, width=80, history=128, use_memory=True):
        super().__init__()
        self.history = history
        self.use_memory = use_memory
        self.embedding = nn.Embedding(ALPHABET + 1, 32)
        self.recurrence = nn.GRU(32, width, num_layers=2, batch_first=True)
        self.head = nn.Linear(width, ALPHABET)
        if use_memory:
            self.query = nn.Linear(width, 32)
            self.key = nn.Linear(width, 32)
            self.gate = nn.Linear(width, 1)
            self.distance = nn.Parameter(torch.zeros(history))
            self.memory_scale = nn.Parameter(torch.tensor(0.))

    def memory_scores(self, query, keys):
        return query @ keys.transpose(-1, -2) * self.memory_scale.exp().clamp(.1, 10.) / sqrt(keys.shape[-1])

    def forward(self, values):
        start = values.new_full((len(values), 1), BOS)
        shifted = torch.cat((start, values[:, :-1]), dim=1)
        features, _ = self.recurrence(self.embedding(shifted))
        logits = self.head(features)
        if not self.use_memory:
            return logits.log_softmax(dim=-1)
        positions = torch.arange(values.shape[1], device=values.device)
        distance = positions[:, None] - positions[None, :]
        visible = (distance > 0) & (distance <= self.history)
        bias = self.distance[(distance - 1).clamp(0, self.history - 1)]
        scores = self.memory_scores(self.query(features), self.key(features)) + bias
        weights = scores.masked_fill(~visible, -1e4).softmax(dim=-1) * visible
        copies = weights @ F.one_hot(values, ALPHABET).to(weights.dtype)
        gate = self.gate(features).sigmoid() * visible.any(dim=-1)[None, :, None]
        return ((1 - gate) * logits.softmax(dim=-1) + gate * copies).clamp_min(1e-12).log()

    def stream(self):
        return MemoryStream(self)


class MemoryStream:
    """Keep exactly the keys and symbols that are available to the decoder."""

    def __init__(self, model):
        self.model = model
        self.state = None
        self.keys = deque(maxlen=model.history)
        self.values = deque(maxlen=model.history)
        self.current_key = None

    def step(self, previous):
        model = self.model
        if model.use_memory and self.current_key is not None:
            self.keys.append(self.current_key)
            self.values.append(previous)
        output, self.state = model.recurrence(model.embedding(previous[:, None]), self.state)
        features = output[:, 0]
        logits = model.head(features)
        if not model.use_memory:
            return logits.log_softmax(dim=-1)
        self.current_key = model.key(features)
        if not self.keys:
            return logits.log_softmax(dim=-1)
        keys = torch.stack(tuple(self.keys), dim=1)
        symbols = torch.stack(tuple(self.values), dim=1)
        content = model.memory_scores(model.query(features)[:, None, :], keys).squeeze(1)
        weights = (content + model.distance[:len(self.keys)].flip(0)).softmax(dim=-1)
        copies = torch.bmm(weights[:, None, :], F.one_hot(symbols, ALPHABET).to(weights.dtype)).squeeze(1)
        gate = model.gate(features).sigmoid()
        return ((1 - gate) * logits.softmax(dim=-1) + gate * copies).clamp_min(1e-12).log()
