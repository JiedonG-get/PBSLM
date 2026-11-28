"""Reversible online readout for the native model's confirmed experience."""

from dataclasses import asdict, dataclass
import hashlib
import json
from time import perf_counter

import torch

from models.duplex_lm import file_sha256
from runtime.duplex import DuplexEngine, Pulse, THINK_EVERY
from runtime.duplex_tokens import END, SPEAK, THINK


@dataclass(frozen=True)
class MemoryConfig:
    regularization: float = 0.004
    minimum_similarity: float = 0.95
    target_margin: float = 8.0
    answer_tokens: int = 24

    def __post_init__(self):
        if not 0 < self.regularization < 1 or not 0 < self.minimum_similarity < 1:
            raise ValueError("invalid native memory regularization or match threshold")
        if not 0 < self.target_margin <= 15 or not 1 <= self.answer_tokens <= 64:
            raise ValueError("invalid native memory margin or answer budget")


class NativeMemory:
    """Fit a compact vocabulary residual from native features and explicit feedback."""

    def __init__(self, model, tokenizer, checkpoint, *, config=MemoryConfig(), precision="float32"):
        self.encoder = DuplexEngine(model, tokenizer, precision=precision)
        self.config = config
        self.device = self.encoder.device
        self.width = model.config.width
        self.fingerprint = hashlib.sha256(json.dumps({
            "format": "pbslm.duplex.memory.v1", "model_sha256": file_sha256(checkpoint),
            "config": asdict(config), "precision": precision,
        }, sort_keys=True).encode()).hexdigest()
        self.keys = torch.empty((0, self.width), device=self.device)
        self.targets = torch.empty(0, dtype=torch.long, device=self.device)
        self.readout = torch.empty((self.width, 0), device=self.device)

    def checkpoint(self):
        # Compact JSON yields exact round trips through float32 and a stable content hash.
        return json.dumps({
            "keys": self.keys.cpu().tolist(), "targets": self.targets.cpu().tolist(),
            "readout": self.readout.cpu().tolist(),
        }, separators=(",", ":"), allow_nan=False).encode()

    def restore(self, weights):
        data = json.loads(weights)
        keys = torch.tensor(data["keys"], dtype=torch.float32, device=self.device).reshape(-1, self.width)
        targets = torch.tensor(data["targets"], dtype=torch.long, device=self.device)
        readout = torch.tensor(data["readout"], dtype=torch.float32, device=self.device)
        if (keys.size(0) > 1024 or readout.shape != (self.width, len(targets))
                or targets.ndim != 1 or targets.unique().numel() != len(targets)
                or not torch.isfinite(keys).all() or not torch.isfinite(readout).all()
                or (targets < 0).any() or (targets >= self.encoder.tokenizer.vocab_size).any()):
            raise ValueError("invalid native memory snapshot")
        self.keys, self.targets, self.readout = keys, targets, readout

    @torch.inference_mode()
    def fit(self, records):
        start = perf_counter()
        vectors, targets, boosts = [], [], []
        for record in records:
            tokens = self.encoder.tokenizer.encode(record.answer.strip())
            if not tokens or len(tokens) > self.config.answer_tokens or len(record.question) > 2048:
                raise ValueError("feedback question or answer exceeds the native memory budget")
            language = "zh" if any("\u3400" <= char <= "\u9fff" for char in record.question) else "en"
            cursor = self.encoder.initial(language)
            ids, _, _ = Pulse(text=record.question).wire(self.encoder.tokenizer)
            positions = range(1, len(ids) - 1)
            if self.encoder.model.config.response_context:
                cursor = self.encoder.advance(cursor, ids, copy_positions=positions)
                cursor = self.encoder.control(cursor, SPEAK)
            else:
                cursor = self.encoder.advance(cursor, [*ids, SPEAK], copy_positions=positions)
            for index, target in enumerate([*tokens, END]):
                if index and index % THINK_EVERY == 0:
                    cursor = self.encoder.advance(cursor, [THINK])
                scores = self.encoder.scores(cursor)[0]
                vectors.append(torch.nn.functional.normalize(cursor.hidden[0].float(), dim=0))
                targets.append(target)
                boosts.append((scores.max() - scores[target] + self.config.target_margin).clamp(0, 30))
                cursor = self.encoder.advance(cursor, [target])
        if len(vectors) > 1024:
            raise ValueError("native memory feature capacity exceeded")
        if vectors:
            keys = torch.stack(vectors)
            labels = torch.tensor(targets, dtype=torch.long, device=self.device)
            unique, mapping = labels.unique(return_inverse=True)
            supervised = torch.zeros((len(keys), len(unique)), device=self.device)
            supervised.scatter_(1, mapping[:, None], torch.stack(boosts).view(-1, 1))
            gram = keys @ keys.T
            gram.diagonal().add_(self.config.regularization)
            residual = keys.T @ torch.linalg.solve(gram, supervised)
        else:
            keys = self.keys[:0]
            unique = self.targets[:0]
            residual = self.readout[:, :0]
        self.keys, self.targets, self.readout = keys, unique, residual
        return {"steps": len(vectors), "retained_records": len(records), "seconds": perf_counter() - start}

    def adjust(self, hidden, scores):
        if not len(self.keys):
            return scores
        q = torch.nn.functional.normalize(hidden[0].float(), dim=0)
        similarity = (self.keys @ q).amax()
        if float(similarity) < self.config.minimum_similarity:
            return scores
        return scores.index_add(0, self.targets, q @ self.readout)
