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
    copy_ids: torch.Tensor | None = None

    @property
    def cache_bytes(self):
        return sum(value.numel() * value.element_size()
                   for value in (self.keys, self.values, self.valid, self.log_support, self.copy_ids)
                   if value is not None)


class KnowledgeLM(nn.Module):
    """Keep knowledge out of the text recurrence so a refresh can reuse its state."""

    def __init__(self, config, field_width, *, knowledge=True, pointer=False):
        super().__init__()
        if field_width < 1:
            raise ValueError("fact field width must be positive")
        self.config = config
        self.field_width = field_width
        self.knowledge = knowledge
        if pointer and not knowledge:
            raise ValueError("the field pointer requires knowledge attention")
        self.pointer = pointer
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
        if pointer:
            self.copy_query = nn.Linear(width, width, bias=False)
            self.copy_slots = nn.Linear(width, 3 * field_width, bias=False)
            self.copy_gate = nn.Linear(width, 1)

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
        copy_ids = None
        if self.pointer:
            ids = facts.flatten(2)
            copy_ids = torch.cat((ids, ids.new_zeros((len(ids), 1, ids.size(-1)))), dim=1)
        return KnowledgeKV(keys, values, valid, weights, copy_ids)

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

    def logits(self, hidden, memory=None, *, return_alignment=False, return_attention=False):
        if memory is not None:
            query = self.query(hidden)
            scores = (query @ memory.keys.transpose(1, 2)).float() / self.config.width ** .5
            scores = scores + memory.log_support[:, None, :]
            scores = scores.masked_fill(~memory.valid[:, None, :], -torch.inf)
            retrieved = self.read(scores.softmax(dim=-1).to(memory.values.dtype) @ memory.values)
            gate = self.gate(torch.cat((hidden, retrieved), dim=-1)).sigmoid()
            hidden = self.fusion_norm(hidden + gate * retrieved)
        logits = F.linear(hidden, self.tokens.weight)
        if return_attention:
            if memory is None or return_alignment:
                raise ValueError("return the fact attention for a compiled knowledge set")
            return logits, scores
        if memory is None or memory.copy_ids is None:
            if return_alignment:
                raise ValueError("alignment requires compiled field pointers")
            return logits
        valid = memory.valid[:, None, :, None] & (memory.copy_ids[:, None, :, :] != 0)
        copy_keys = self.tokens(memory.copy_ids)
        field_logits = torch.einsum("bld,bfkd->blfk", self.copy_query(hidden), copy_keys).float()
        field_logits /= self.config.width ** .5
        field_logits = field_logits + self.copy_slots(hidden).float()[:, :, None, :] + scores[:, :, :, None]
        alignment = field_logits.masked_fill(~valid, -1e4).flatten(2)
        weights = alignment.softmax(dim=-1)
        weights = weights * valid.flatten(2)
        copy = logits.float().new_zeros(logits.shape)
        indices = memory.copy_ids.flatten(1)[:, None, :].expand(-1, logits.size(1), -1)
        copy.scatter_add_(-1, indices, weights)
        gate_logits = self.copy_gate(hidden).float()
        gate = gate_logits.sigmoid() * valid.flatten(2).any(dim=-1, keepdim=True)
        probability = (1 - gate) * logits.float().softmax(dim=-1) + gate * copy
        output = probability.clamp_min(1e-12).log()
        return (output, alignment, gate_logits.squeeze(-1)) if return_alignment else output

    def forward(self, tokens, *, memory=None, state=None, keep_state=False):
        hidden, updated = self.encode(tokens, state=state, keep_state=keep_state)
        return self.logits(hidden, memory), updated
