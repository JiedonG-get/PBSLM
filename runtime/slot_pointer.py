"""A bounded extractive reader over relation tokens and question-local variables."""

from functools import lru_cache
from hashlib import blake2s

import torch
from torch import nn
from torch.nn import functional as F

from runtime.abstract_reader import FUNCTION, MONTHS, QUESTION, RELATIONS, TOKENS, WORD, stem


CHARS = tuple(".,:;?!%–-")
VARIABLES = tuple(f"var{i}" for i in range(8))
VOCABULARY = ("pad", "unknown", "other", "name", "number", "year", "month", *VARIABLES,
              *CHARS, *(f"q={value}" for value in sorted(QUESTION)),
              *(f"f={value}" for value in sorted(FUNCTION)), *(f"r={value}" for value in sorted(set(RELATIONS.values()))))
CODES = {label: index for index, label in enumerate(VOCABULARY)}
LEXICAL_WIDTH = 2048
QUERY_LENGTH, WINDOW, STRIDE, MAX_SPAN = 32, 224, 168, 16


def tokenize(text):
    return [(piece.group(), piece.start(), piece.end()) for piece in TOKENS.finditer(text)]


def symbols(question):
    matches = tokenize(question)
    terms = [token.casefold() for token, _, _ in matches]
    anchors = tuple(dict.fromkeys(stem(word) for word in terms
                                 if WORD.match(word) and word not in FUNCTION | QUESTION and word not in RELATIONS))
    return matches, {word: f"var{i}" for i, word in enumerate(anchors[:len(VARIABLES)])}


def typed(piece, variables):
    text = piece.casefold()
    if not WORD.match(piece):
        return text
    if text in QUESTION:
        return f"q={text}"
    if text in RELATIONS:
        return f"r={RELATIONS[text]}"
    if text in FUNCTION:
        return f"f={text}"
    variable = variables.get(stem(text))
    if variable is not None:
        return variable
    if text in MONTHS:
        return "month"
    if text.isdecimal():
        return "year" if text.isascii() and len(text) == 4 and 1000 <= int(text) <= 2100 else "number"
    return "name" if piece[0].isupper() else "other"


@lru_cache(maxsize=65536)
def word_code(piece):
    value = blake2s(piece.casefold().encode(), digest_size=4, person=b"PBSword").digest()
    return 1 + int.from_bytes(value, "little") % LEXICAL_WIDTH


def represent(matches, variables):
    return [(CODES.get(typed(piece, variables), CODES["unknown"]), word_code(piece)) for piece, _, _ in matches]


def window_starts(tokens):
    if tokens <= WINDOW:
        return (0,)
    return (*range(0, tokens - WINDOW, STRIDE), tokens - WINDOW)


class SlotPointer(nn.Module):
    """Score an evidence pointer with a low-rank interaction between both endpoints."""

    def __init__(self, width=48, interactions=8, lexical=False):
        super().__init__()
        self.types = nn.Embedding(len(CODES), width, padding_idx=0)
        self.lexical = nn.Embedding(LEXICAL_WIDTH + 1, width, padding_idx=0) if lexical else None
        self.query_filter = nn.Conv1d(width, width, 3, padding=1)
        self.context_filter = nn.Conv1d(width, width, 5, padding=2)
        self.cross = nn.Linear(width * 3, width)
        self.context_output = nn.Conv1d(width, width, 7, padding=3)
        self.start = nn.Linear(width, 1)
        self.end = nn.Linear(width, 1)
        self.left = nn.Linear(width, interactions)
        self.right = nn.Linear(width, interactions)
        self.length_prior = nn.Parameter(torch.zeros(MAX_SPAN))
        self.null = nn.Linear(width, 1)

    def embed(self, values):
        features = self.types(values[..., 0])
        if self.lexical is not None:
            features = features + self.lexical(values[..., 1])
        return features

    def forward(self, question, passage):
        qmask = question[..., 0] != 0
        cmask = passage[..., 0] != 0
        qembed = self.embed(question)
        cembed = self.embed(passage)
        query = F.silu(self.query_filter(qembed.transpose(1, 2)).transpose(1, 2))
        local = F.silu(self.context_filter(cembed.transpose(1, 2)).transpose(1, 2))
        attention = torch.bmm(local, query.transpose(1, 2)) * (query.shape[-1] ** -.5)
        attention = attention.masked_fill(~qmask[:, None, :], -1e4).softmax(dim=-1)
        matched = torch.bmm(attention, query)
        cross = F.silu(self.cross(torch.cat((local, matched, local * matched), dim=-1))) * cmask[..., None]
        hidden = cross + F.silu(self.context_output(cross.transpose(1, 2)).transpose(1, 2))
        start, end = self.start(hidden).squeeze(-1), self.end(hidden).squeeze(-1)
        left, right = self.left(hidden), self.right(hidden)
        stop = torch.arange(passage.shape[1], device=passage.device)[:, None] + torch.arange(MAX_SPAN, device=passage.device)
        valid = stop < passage.shape[1]
        stop = stop.clamp(max=passage.shape[1] - 1)
        interaction = torch.einsum("bti,btli->btl", left, right[:, stop])
        scores = start[..., None] + end[:, stop] + self.length_prior + interaction
        scores = scores.masked_fill(~(cmask[..., None] & cmask[:, stop] & valid), -torch.inf)
        pooled = (query * qmask[..., None]).sum(dim=1) / qmask.sum(dim=1, keepdim=True).clamp_min(1)
        return scores, self.null(pooled).squeeze(-1)


def pointer_loss(scores, null, targets):
    flat = scores.flatten(1)
    origin = targets[..., 0].clamp_min(0)
    lengths = targets[..., 1].clamp_min(0)
    span_score = scores[torch.arange(scores.shape[0], device=scores.device)[:, None], origin, lengths]
    valid = targets[..., 0] >= 0
    span_scores = span_score.masked_fill(~valid, -torch.inf)
    positive = torch.cat((span_scores, null[:, None].masked_fill(valid.any(dim=-1, keepdim=True), -torch.inf)), dim=-1)
    partition = torch.cat((flat, null[:, None]), dim=-1).logsumexp(dim=-1)
    return (partition - positive.logsumexp(dim=-1)).mean()
