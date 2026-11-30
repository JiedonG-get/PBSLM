"""Score whether a particular observation supports a candidate tuple."""

from functools import lru_cache
from hashlib import blake2b
import re

import torch
from torch import nn

from models.graph_relation_text import bags


STATES = ("supported", "contradicted", "unknown")
VOCABULARY = 8192
FORMAT = "pbslm.tuple_verifier.v1"
@lru_cache(maxsize=32768)
def address(value):
    return int.from_bytes(blake2b(value.encode(), digest_size=8).digest(), "little") % VOCABULARY


def evidence_features(evidence, fields):
    if not isinstance(evidence, str) or len(fields) != 3 or any(not isinstance(field, str) or not field.strip() for field in fields):
        raise ValueError("pass evidence text and three nonempty tuple fields")
    roles = {field.casefold(): role for field, role in zip(fields, ("@subject", "@relation", "@object"), strict=True)}
    names = reversed(sorted(roles, key=len))
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(name) for name in names) + r")(?!\w)"
    # The role markers transfer across entities whose names have never occurred in training.
    marked = re.sub(pattern, lambda match: f" {roles[match.group()]} ", evidence.casefold())
    words = ["<start>", *re.findall(r"@\w+|\w+|[^\w\s]", marked), "<end>"]
    features = ["bias"]
    for role in roles.values():
        if role in words:
            features.append(role + ":present")
        else:
            features.append(role + ":missing")
    for width in (1, 2, 3):
        features.extend(" ".join(words[index:index + width]) for index in range(len(words) + 1 - width))
    order = [word for word in words if word in roles.values()]
    features.extend(("order:" + " ".join(order), "predicate:" + fields[1].casefold()))
    features.extend(fields[1].casefold() + ":" + value for value in features[:4])
    return tuple(sorted({address(item) for item in features}))


class TupleVerifier(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.embeddings = nn.EmbeddingBag(VOCABULARY, width, mode="mean", include_last_offset=True)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, len(STATES)))

    def forward(self, tokens, offsets):
        return self.head(self.embeddings(tokens, offsets))

    @torch.inference_mode()
    def score(self, rows, *, temperature=1.):
        device = self.embeddings.weight.device
        features = [evidence_features(evidence, fields) for evidence, fields in rows]
        if not features:
            return []
        result = []
        for start in range(0, len(features), 256):
            tokens, offsets = bags(features[start:start + 256])
            result.extend((self(tokens.to(device), offsets.to(device)) / temperature).softmax(dim=-1).cpu().tolist())
        return [dict(zip(STATES, probs, strict=True)) for probs in result]

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["format"] != FORMAT:
            raise ValueError("unsupported tuple verifier checkpoint")
        model = cls(checkpoint["width"])
        model.load_state_dict(checkpoint["state"])
        return model.eval(), checkpoint["temperature"]
