"""Extractive open-language reading on the project's independently pretrained backbone."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models.parallel_stream import StreamConfig, StreamModel


FORMAT = "pbslm.native_qa_reader.v1"


class NativeQAReader(nn.Module):
    def __init__(self, backbone, *, reader_width=96):
        super().__init__()
        self.backbone = backbone
        self.reader_width = reader_width
        self.context = nn.GRU(backbone.config.width, reader_width, batch_first=True, bidirectional=True)
        self.boundaries = nn.Linear(2 * reader_width, 2)

    def forward(self, tokens, lengths):
        embeddings = self.backbone.tokens(tokens)
        hidden, _ = self.backbone.encode(embeddings)
        packed = pack_padded_sequence(hidden, lengths.cpu(), batch_first=True, enforce_sorted=False)
        contextual, _ = self.context(packed)
        contextual, _ = pad_packed_sequence(contextual, batch_first=True, total_length=tokens.size(1))
        logits = self.boundaries(contextual)
        valid = torch.arange(tokens.size(1), device=tokens.device)[None] < lengths.to(tokens.device)[:, None]
        return logits.masked_fill(~valid[..., None], -1e4)


def load_native_reader(path, device="cpu"):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["format"] != FORMAT:
        raise ValueError("unsupported native QA reader format")
    model = NativeQAReader(StreamModel(StreamConfig(**payload["config"])), reader_width=payload["reader_width"])
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload
