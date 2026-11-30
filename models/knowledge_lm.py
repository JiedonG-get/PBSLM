"""Read compiled facts from a stateful, autoregressive PBSLM."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from models.duplex_lm import DuplexBlock, StreamState


@dataclass(frozen=True)
class KnowledgeKV:
    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor
    log_support: torch.Tensor

    @property
    def cache_bytes(self):
        return sum(value.numel() * value.element_size()
                   for value in (self.keys, self.values, self.valid, self.log_support))


class KnowledgeLM(nn.Module):
    """Keep knowledge out of the text recurrence so a refresh can reuse its state."""

    def __init__(self, config, field_width, *, knowledge=True):
        super().__init__()
        if field_width < 1:
            raise ValueError("fact field width must be positive")
        self.config = config
        self.field_width = field_width
        self.knowledge = knowledge
        width = config.width
        self.tokens = nn.Embedding(config.vocab, width)
        nn.init.normal_(self.tokens.weight, std=.02)
        self.blocks = nn.ModuleList(DuplexBlock(config) for _ in range(config.depth))
        self.norm = nn.RMSNorm(width)
        if knowledge:
            self.fact_norm = nn.RMSNorm(width)
            self.fields = nn.Linear(3 * field_width * width, width)
            self.keys_values = nn.Linear(width, 2 * width, bias=False)
            self.query = nn.Linear(width, width, bias=False)
            self.read = nn.Linear(width, width, bias=False)
            self.gate = nn.Linear(2 * width, width)
            self.fusion_norm = nn.RMSNorm(width)

    def compile(self, facts, valid, support):
        """Encode [batch, fact, field, token] tensors, including a null attention slot."""
        if not self.knowledge:
            raise ValueError("this model was configured without knowledge attention")
        if facts.ndim != 4 or facts.shape[-2:] != (3, self.field_width):
            raise ValueError("facts must have three fixed-width fields")
        if facts.shape[:2] != valid.shape or valid.shape != support.shape or valid.dtype != torch.bool:
            raise ValueError("fact masks and support must match the candidate shape")
        encoded = self.tokens(facts).flatten(2)
        hidden = self.fact_norm(F.gelu(self.fields(encoded)))
        keys, values = self.keys_values(hidden).chunk(2, dim=-1)
        keys = torch.cat((keys, keys.new_zeros((len(keys), 1, keys.size(-1)))), dim=1)
        values = torch.cat((values, values.new_zeros((len(values), 1, values.size(-1)))), dim=1)
        valid = torch.cat((valid, valid.new_ones((len(valid), 1))), dim=1)
        weights = support.float().clamp(1e-7, 1.0).log()
        weights = torch.cat((weights, weights.new_zeros((len(weights), 1))), dim=1)
        return KnowledgeKV(keys, values, valid, weights)

    def encode(self, tokens, *, state=None, keep_state=False):
        if tokens.ndim != 2 or not 1 <= tokens.shape[1] <= self.config.window:
            raise ValueError("text must be packed into one attention window")
        hidden = self.tokens(tokens)
        position = state.position if state is not None else 0
        layers = []
        for index, block in enumerate(self.blocks):
            previous = state.layers[index] if state is not None else None
            hidden, updated = block(hidden, start=position, previous=previous, keep_state=keep_state)
            if keep_state:
                layers.append(updated)
        state = StreamState(position + tokens.shape[1], tuple(layers)) if keep_state else None
        return self.norm(hidden), state

    def logits(self, hidden, memory=None):
        if memory is not None:
            query = self.query(hidden)
            scores = (query @ memory.keys.transpose(1, 2)).float() / self.config.width ** .5
            scores = scores + memory.log_support[:, None, :]
            scores = scores.masked_fill(~memory.valid[:, None, :], -torch.inf)
            retrieved = self.read(scores.softmax(dim=-1).to(memory.values.dtype) @ memory.values)
            gate = self.gate(torch.cat((hidden, retrieved), dim=-1)).sigmoid()
            hidden = self.fusion_norm(hidden + gate * retrieved)
        return F.linear(hidden, self.tokens.weight)

    def forward(self, tokens, *, memory=None, state=None, keep_state=False):
        hidden, updated = self.encode(tokens, state=state, keep_state=keep_state)
        return self.logits(hidden, memory), updated
