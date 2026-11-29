"""Contextual evidence features for directed relation candidates."""

import math

import torch
from transformers import AutoModel, AutoTokenizer

from models.file_hash import file_sha256
from models.graph_relation_text import Mention


FORMAT = "pbslm.graph_relation_encoder.v1"
BGE_WEIGHTS = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
KINDS = ("PER", "ORG", "LOC", "TIME", "NUM", "MISC")


class RelationEncoder:
    def __init__(self, directory, device="cpu"):
        if file_sha256(directory / "model.safetensors") != BGE_WEIGHTS:
            raise ValueError("the relation encoder requires the pinned BGE checkpoint")
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True).eval().to(device)
        self.device = torch.device(device)
        self.width = 4 * self.model.config.hidden_size + 2 * (len(KINDS) + 1) + 5

    @torch.inference_mode()
    def embed(self, sentences, *, batch_size=48):
        """Yield pairs anchored in each sentence and their ordered feature rows."""
        for first in range(0, len(sentences), batch_size):
            batch = sentences[first:first + batch_size]
            inputs = self.tokenizer([words for words, _ in batch], is_split_into_words=True, padding=True,
                                    truncation=True, max_length=192, return_tensors="pt")
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                hidden = self.model(**inputs.to(self.device)).last_hidden_state.cpu().float()
            for index, (words, mentions) in enumerate(batch):
                word_positions = {}
                for position, word in enumerate(inputs.word_ids(index)):
                    if word is not None:
                        word_positions.setdefault(word, []).append(position)
                pooled = {}
                for mention in dict.fromkeys(mentions):
                    if mention.end > len(words):
                        raise ValueError("mention range exceeds sentence tokens")
                    ids = [position for word in range(mention.start, mention.end)
                           for position in word_positions.get(word, ())]
                    if ids and mention.end - 1 in word_positions:
                        pooled[mention] = hidden[index, ids].mean(dim=0)
                rows, edges = [], []
                for head, x in pooled.items():
                    for tail, y in pooled.items():
                        if head.entity == tail.entity or (head.start < tail.end and tail.start < head.end):
                            continue
                        features = [int(head.kind == kind) for kind in KINDS]
                        features += [int(head.kind not in KINDS)]
                        features += [int(tail.kind == kind) for kind in KINDS]
                        features += [int(tail.kind not in KINDS)]
                        early, late = sorted((head, tail), key=lambda mention: mention.start)
                        gap = late.start - early.end
                        features += [float(head.start < tail.start), float(gap == 0), float(1 <= gap <= 4),
                                     float(5 <= gap <= 12), float(gap > 12)]
                        rows.append(torch.cat((x, y, x * y, hidden[index, 0], torch.tensor(features))))
                        edges.append((head.entity, tail.entity))
                yield edges, torch.stack(rows) if rows else torch.empty((0, self.width))


class ContextRelationModel(torch.nn.Module):
    def __init__(self, width, relations):
        super().__init__()
        self.relations = tuple(relations)
        self.width = width
        self.layers = torch.nn.Sequential(torch.nn.Linear(width, 128), torch.nn.LayerNorm(128), torch.nn.GELU(),
                                          torch.nn.Dropout(.15), torch.nn.Linear(128, len(relations)))

    def forward(self, features):
        return self.layers(features)

    def checkpoint(self, threshold):
        return {"format": FORMAT, "relations": self.relations, "input_width": self.width, "threshold": threshold,
                "weights": self.state_dict()}

    @classmethod
    def load(cls, checkpoint, directory, device="cpu"):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["format"] != FORMAT:
            raise ValueError("unsupported contextual relation classifier checkpoint")
        encoder = RelationEncoder(directory, device)
        if encoder.width != saved["input_width"]:
            raise ValueError("relation encoder and classifier widths differ")
        model = cls(encoder.width, saved["relations"])
        model.load_state_dict(saved["weights"])
        return ContextRelationProposer(encoder, model.to(device).eval()), saved["threshold"]


class ContextRelationProposer:
    def __init__(self, encoder, classifier):
        self.encoder = encoder
        self.classifier = classifier

    @torch.inference_mode()
    def propose(self, tokens, mentions, *, threshold):
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between zero and one")
        (edges, features), = self.encoder.embed([(tokens, mentions)])
        scores = self.classifier(features.to(self.encoder.device)).sigmoid().cpu().tolist()
        strongest = {}
        for (head, tail), row in zip(edges, scores, strict=True):
            for relation, probability in zip(self.classifier.relations, row, strict=True):
                if probability >= threshold:
                    edge = head, relation, tail
                    strongest[edge] = max(strongest.get(edge, 0.), probability)
        return [{"edge": list(edge), "confidence": value} for edge, value in sorted(strongest.items())]
