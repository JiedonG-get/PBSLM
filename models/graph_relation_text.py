"""A compact text-to-edge classifier over explicitly marked mentions."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
import math
import re

import torch


TOKEN_WIDTH = 8192
FORMAT = "pbslm.graph_relation_text.v1"
WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Mention:
    entity: int
    start: int
    end: int
    kind: str = ""

    def __post_init__(self):
        if type(self.entity) is not int or self.entity <= 0 or not isinstance(self.kind, str):
            raise ValueError("mentions require a positive entity ID and optional type")
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError("mentions require a nonempty token range")


def tokenize(text):
    return [match.group() for match in WORD.finditer(text)]


@lru_cache(maxsize=32768)
def feature_id(feature):
    return int.from_bytes(blake2b(feature.encode(), digest_size=8).digest(), "little") % TOKEN_WIDTH


def pair_features(tokens, head, tail, *, types_only=False):
    head_first = head.start < tail.start
    early, late = (head, tail) if head_first else (tail, head)
    before = max(0, early.start - 12)
    after = min(len(tokens), late.end + 12)
    between = late.start - early.end
    direction = "forward" if head_first else "reverse"
    kind = f"{head.kind.casefold()}>{tail.kind.casefold()}"
    features = ["bias", direction, kind, kind + direction, "gap" + str(min(5, between.bit_length()))]
    if not types_only:
        context = [*tokens[before:early.start], "@head" if head_first else "@tail",
                   *tokens[early.end:late.start], "@tail" if head_first else "@head", *tokens[late.end:after]]
        if len(context) > 96:
            context = [*context[:48], "@gap", *context[-48:]]
        for width in (1, 2, 3):
            for index in range(len(context) + 1 - width):
                phrase = " ".join(context[index:index + width]).casefold()
                features.extend((phrase, direction + "/" + phrase))
                if width <= 2:
                    features.append(kind + "/" + phrase)
    return tuple(sorted({feature_id(value) for value in features}))


def candidates(tokens, mentions, *, types_only=False):
    if not tokens or any(not isinstance(token, str) or not token for token in tokens):
        raise ValueError("a sentence must contain nonempty tokens")
    mentions = tuple(dict.fromkeys(mentions))
    if any(mention.end > len(tokens) for mention in mentions):
        raise ValueError("mention range exceeds sentence tokens")
    for head in mentions:
        for tail in mentions:
            if head.entity != tail.entity and (head.end <= tail.start or tail.end <= head.start):
                yield head.entity, tail.entity, pair_features(tokens, head, tail, types_only=types_only)


def bags(rows):
    positions = [0]
    values = []
    for row in rows:
        values.extend(row)
        positions.append(len(values))
    return torch.tensor(values, dtype=torch.long), torch.tensor(positions, dtype=torch.long)


class GraphRelationText(torch.nn.Module):
    def __init__(self, relations, *, width=48, types_only=False):
        super().__init__()
        self.relations = tuple(relations)
        if not self.relations or len(set(self.relations)) != len(self.relations):
            raise ValueError("provide unique relation IDs")
        if any(type(value) is not int or value <= 0 for value in self.relations):
            raise ValueError("relation IDs must be positive integers")
        self.types_only = types_only
        self.features = torch.nn.EmbeddingBag(TOKEN_WIDTH, width, mode="mean", include_last_offset=True)
        self.layers = torch.nn.Sequential(torch.nn.LayerNorm(width), torch.nn.Linear(width, width),
                                          torch.nn.GELU(), torch.nn.Linear(width, len(self.relations)))

    def forward(self, values, offsets):
        return self.layers(self.features(values, offsets))

    def probabilities(self, rows):
        outputs = []
        with torch.inference_mode():
            for first in range(0, len(rows), 512):
                values, offsets = bags(rows[first:first + 512])
                device = self.features.weight.device
                outputs.append(self(values.to(device), offsets.to(device)).sigmoid().cpu())
        return torch.cat(outputs) if outputs else torch.empty(0, len(self.relations))

    def propose(self, tokens, mentions, *, threshold):
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between zero and one")
        rows = list(candidates(tokens, mentions, types_only=self.types_only))
        probabilities = self.probabilities([row[2] for row in rows])
        strongest = {}
        for (head, tail, _), scores in zip(rows, probabilities.tolist(), strict=True):
            for relation, confidence in zip(self.relations, scores, strict=True):
                if confidence >= threshold:
                    edge = head, relation, tail
                    strongest[edge] = max(confidence, strongest.get(edge, 0.))
        return [{"edge": list(edge), "confidence": score} for edge, score in sorted(strongest.items())]

    def checkpoint(self, threshold):
        return {"format": FORMAT, "relations": self.relations, "width": self.features.embedding_dim,
                "types_only": self.types_only, "threshold": threshold, "weights": self.state_dict()}

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["format"] != FORMAT:
            raise ValueError("unsupported relation classifier checkpoint")
        model = cls(saved["relations"], width=saved["width"], types_only=saved["types_only"])
        model.load_state_dict(saved["weights"])
        return model.eval(), saved["threshold"]
