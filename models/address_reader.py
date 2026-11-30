"""A constant-size learned byte span reader for compositional fact addresses."""

from dataclasses import dataclass
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


FORMAT = "pbslm.address_reader.v1"


@dataclass(frozen=True)
class Address:
    site: int
    region: int
    attribute: int
    confidence: float

    @property
    def key(self):
        return self.site, self.region, self.attribute


class AddressReader(nn.Module):
    def __init__(self, embedding=32, width=48, attribute_spans=False, local_spans=False, address_kind="coded"):
        super().__init__()
        self.embedding_width = embedding
        self.width = width
        self.attribute_spans = attribute_spans
        self.local_spans = local_spans
        if address_kind not in ("coded", "graph"):
            raise ValueError("unsupported learned address kind")
        self.address_kind = address_kind
        self.embedding = nn.Embedding(257, embedding, padding_idx=0)
        labels = 5 if attribute_spans else 3
        if local_spans:
            self.encoder = nn.Conv1d(embedding, width, 9, padding=4)
            self.roles = nn.Conv1d(width, labels, 9, padding=4)
            features = width
        else:
            self.encoder = nn.GRU(embedding, width, batch_first=True, bidirectional=True)
            self.roles = nn.Linear(2 * width, labels)
            features = 2 * width
        self.attribute = nn.Sequential(nn.Linear(2 * features, width), nn.SiLU(), nn.Linear(width, 3))

    def forward(self, tokens, lengths):
        if self.local_spans:
            encoded = F.silu(self.encoder(self.embedding(tokens).transpose(1, 2)))
            role_logits = self.roles(encoded).transpose(1, 2)
            hidden = encoded.transpose(1, 2)
        else:
            packed = pack_padded_sequence(self.embedding(tokens), lengths.cpu(), batch_first=True, enforce_sorted=False)
            hidden, _ = self.encoder(packed)
            hidden, _ = pad_packed_sequence(hidden, batch_first=True, total_length=tokens.size(1))
            role_logits = self.roles(hidden)
        mask = torch.arange(tokens.size(1), device=tokens.device)[None] < lengths.to(tokens.device)[:, None]
        mean = (hidden * mask[..., None]).sum(1) / lengths.to(hidden.device)[:, None]
        maximum = hidden.masked_fill(~mask[..., None], -torch.inf).amax(1)
        return role_logits, self.attribute(torch.cat((mean, maximum), dim=-1))

    def loss(self, tokens, lengths, roles, attributes):
        role_logits, attribute_logits = self(tokens, lengths)
        return F.cross_entropy(role_logits.flatten(0, 1), roles.flatten()) + F.cross_entropy(attribute_logits, attributes)

    @torch.inference_mode()
    def read(self, texts, *, maximum_bytes=512):
        device = next(self.parameters()).device
        encoded = [text.encode("utf-8") for text in texts]
        if not encoded:
            return []
        if any(not item or len(item) > maximum_bytes for item in encoded):
            raise ValueError("queries must contain between one and maximum_bytes UTF-8 bytes")
        lengths = torch.tensor([len(item) for item in encoded])
        tokens = torch.zeros(len(encoded), int(lengths.max()), device=device, dtype=torch.long)
        for index, raw in enumerate(encoded):
            tokens[index, :len(raw)] = torch.tensor(list(raw), device=device, dtype=torch.long) + 1
        role_logits, attribute_logits = self(tokens, lengths)
        probabilities = role_logits.softmax(-1).cpu()
        attributes = attribute_logits.softmax(-1).cpu()
        result = []
        for raw, probability, attribute in zip(encoded, probabilities, attributes, strict=True):
            labels = probability[:len(raw)].argmax(-1)
            fields = []
            confidences = []
            patterns = ((1, rb"Q[0-9]{1,9}"), (2, rb"P[0-9]{1,6}")) if self.address_kind == "graph" else (
                (1, rb"S[0-9]{3,8}"), (2, rb"R[0-9]{2}"))
            for role, pattern in patterns:
                indices = (labels == role).nonzero().flatten().tolist()
                if self.address_kind == "graph":
                    # Wikidata IDs are ASCII. Adjacent UTF-8 bytes cannot be part
                    # of a graph span, even when the byte classifier marks them.
                    indices = [index for index in indices if raw[index] < 128]
                selected = bytes(raw[index] for index in indices)
                contiguous = bool(indices) and indices == list(range(indices[0], indices[-1] + 1))
                if not contiguous or re.fullmatch(pattern, selected) is None:
                    break
                fields.append(int(selected[1:]))
                confidences.append(float(probability[indices, role].min()))
            category = int(attribute.argmax())
            if self.attribute_spans:
                attributes_present = [role for role in (3, 4) if bool((labels == role).any())]
                category = attributes_present[0] - 3 if len(attributes_present) == 1 else 2
                if category < 2:
                    indices = (labels == category + 3).nonzero().flatten().tolist()
                    contiguous = indices == list(range(indices[0], indices[-1] + 1))
                    if not contiguous:
                        category = 2
                    else:
                        confidences.append(float(probability[indices, category + 3].min()))
            region_invalid = self.address_kind == "coded" and len(fields) == 2 and fields[1] >= 16
            if len(fields) != 2 or region_invalid or category == 2:
                result.append(None)
            else:
                semantic_confidence = 1. if self.attribute_spans else float(attribute[category])
                result.append(Address(*fields, category, min(*confidences, semantic_confidence)))
        return result


def load_reader(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT:
        raise ValueError("unsupported address-reader checkpoint")
    model = AddressReader(**payload["config"]).to(device)
    model.load_state_dict(payload["model"])
    return model.eval(), payload
