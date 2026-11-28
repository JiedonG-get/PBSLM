"""Extractive open-language reading on the project's independently pretrained backbone."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models.parallel_stream import StreamConfig, StreamModel


FORMAT = "pbslm.native_qa_reader.v1"


class NativeQAReader(nn.Module):
    def __init__(self, backbone, *, reader_width=96, query_attention=False, shared_reverse=False):
        super().__init__()
        self.backbone = backbone
        self.reader_width = reader_width
        self.query_attention = query_attention
        self.shared_reverse = shared_reverse
        self.question_read = nn.MultiheadAttention(backbone.config.width, 6, batch_first=True) if query_attention else None
        self.question_norm = nn.LayerNorm(backbone.config.width) if query_attention else None
        self.context = nn.GRU(backbone.config.width, reader_width, batch_first=True, bidirectional=True)
        self.boundaries = nn.Linear(2 * reader_width, 2)

    def forward(self, tokens, lengths, question_lengths=None):
        embeddings = self.backbone.tokens(tokens)
        hidden, _ = self.backbone.encode(embeddings)
        positions = torch.arange(tokens.size(1), device=tokens.device)[None]
        lengths_on_device = lengths.to(tokens.device)[:, None]
        valid = positions < lengths_on_device
        if self.shared_reverse:
            # Reuse the same recurrent weights on the other direction of each
            # already observed passage. Keep padding outside the reverse pass.
            reversed_positions = torch.where(valid, lengths_on_device - positions - 1, positions)
            coordinates = reversed_positions[:, :, None].expand_as(embeddings)
            reversed_hidden, _ = self.backbone.encode(embeddings.gather(1, coordinates))
            hidden = (hidden + reversed_hidden.gather(1, coordinates)) * .5
        if self.question_read is not None:
            if question_lengths is None:
                raise ValueError("query-aware evidence reading requires question-prefix lengths")
            last_question = int(question_lengths.max())
            question = hidden[:, :last_question]
            mask = torch.arange(last_question, device=tokens.device)[None] >= question_lengths.to(tokens.device)[:, None]
            interpreted, _ = self.question_read(hidden, question, question, key_padding_mask=mask, need_weights=False)
            hidden = self.question_norm(hidden + interpreted)
        packed = pack_padded_sequence(hidden, lengths.cpu(), batch_first=True, enforce_sorted=False)
        contextual, _ = self.context(packed)
        contextual, _ = pad_packed_sequence(contextual, batch_first=True, total_length=tokens.size(1))
        logits = self.boundaries(contextual)
        return logits.masked_fill(~valid[..., None], -1e4)


def load_native_reader(path, device="cpu"):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["format"] != FORMAT:
        raise ValueError("unsupported native QA reader format")
    model = NativeQAReader(StreamModel(StreamConfig(**payload["config"])), reader_width=payload["reader_width"],
                           query_attention=payload.get("query_attention", False),
                           shared_reverse=payload.get("shared_reverse", False))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload
