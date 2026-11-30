"""Learned sentence-to-operation interpretation with copied open-vocabulary operands."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from evaluation.narrative_data import OPERATIONS, tokenize


FORMAT = "pbslm.narrative_reader.v1"


@dataclass(frozen=True)
class Instruction:
    operation: str
    subject: str
    value: str | None
    confidence: float


class NarrativeReader(nn.Module):
    def __init__(self, vocabulary, *, width=48, operations=OPERATIONS):
        super().__init__()
        self.vocabulary = dict(vocabulary)
        self.width = width
        self.operations = tuple(operations)
        self.embedding = nn.Embedding(len(vocabulary) + 2, width, padding_idx=0)
        self.context = nn.GRU(width, width, bidirectional=True, batch_first=True)
        self.roles = nn.Linear(2 * width, 3)
        self.operation = nn.Linear(4 * width, len(self.operations))

    def encode(self, sentences, *, dropout=0.):
        lexical = [tokenize(sentence) for sentence in sentences]
        device = next(self.parameters()).device
        lengths = torch.tensor([len(tokens) for tokens in lexical])
        if not len(sentences) or int(lengths.min()) < 1 or int(lengths.max()) > 128:
            raise ValueError("narrative sentences must contain one to 128 tokens")
        ids = torch.zeros(len(sentences), int(lengths.max()), device=device, dtype=torch.long)
        for row, words in enumerate(lexical):
            ids[row, :len(words)] = torch.tensor([self.vocabulary.get(word.lower(), 1) for word in words], device=device)
        if dropout:
            mask = torch.rand(ids.shape, device=device) < dropout
            ids = torch.where(mask & (ids != 0), 1, ids)
        return ids, lengths, lexical

    def forward(self, tokens, lengths):
        packed = pack_padded_sequence(self.embedding(tokens), lengths, batch_first=True, enforce_sorted=False)
        hidden, _ = self.context(packed)
        hidden, _ = pad_packed_sequence(hidden, batch_first=True, total_length=tokens.size(1))
        mask = torch.arange(tokens.size(1), device=tokens.device)[None] < lengths.to(tokens.device)[:, None]
        average = (hidden * mask[..., None]).sum(1) / lengths.to(tokens.device)[:, None]
        maximum = hidden.masked_fill(~mask[..., None], -torch.inf).amax(1)
        return self.roles(hidden), self.operation(torch.cat((average, maximum), dim=-1))

    @torch.inference_mode()
    def read(self, sentences):
        tokens, lengths, words = self.encode(sentences)
        roles, operation = self(tokens, lengths)
        role_probabilities, operation_probabilities = roles.softmax(-1).cpu(), operation.softmax(-1).cpu()
        instructions = []
        for lexical, role_probability, operation_probability in zip(words, role_probabilities, operation_probabilities, strict=True):
            labels = role_probability[:len(lexical)].argmax(-1)
            operands = []
            confidences = [float(operation_probability.max())]
            for role in (1, 2):
                selected = (labels == role).nonzero().flatten().tolist()
                operands.append(lexical[selected[0]].lower() if len(selected) == 1 else None)
                if len(selected) == 1:
                    confidences.append(float(role_probability[selected[0], role]))
            selected_operation = self.operations[int(operation_probability.argmax())]
            valid = selected_operation == "ignore" or (operands[0] is not None and (selected_operation == "query" or operands[1] is not None))
            instructions.append(Instruction(selected_operation, *operands, min(confidences)) if valid else None)
        return instructions


def load_narrative_reader(path, device="cpu"):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["format"] != FORMAT:
        raise ValueError("unsupported narrative reader checkpoint")
    operations = payload.get("operations", OPERATIONS[:payload["model"]["operation.weight"].size(0)])
    model = NarrativeReader(payload["vocabulary"], width=payload["width"], operations=operations).to(device).eval()
    model.load_state_dict(payload["model"])
    return model, payload
