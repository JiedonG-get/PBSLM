"""Embed a marked lexical occurrence and its surrounding context."""

from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from models.file_hash import file_sha256
from models.graph_relation_encoder import BGE_WEIGHTS


BGE_CHINESE_WEIGHTS = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"


class ConceptContextEncoder:
    def __init__(self, directory, device, *, expected_weights=BGE_WEIGHTS):
        directory = Path(directory)
        if file_sha256(directory / "model.safetensors") != expected_weights:
            raise ValueError("provide the pinned BGE text encoder")
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True).eval().to(self.device)

    @torch.inference_mode()
    def encode(self, rows, *, mask_target=False):
        batches = []
        for start in range(0, len(rows), 64):
            batch = []
            for tokens, index in rows[start:start + 64]:
                if not 0 <= index < len(tokens):
                    raise ValueError("target index is outside the sentence")
                left = max(0, index - 48)
                batch.append((tokens[left:index + 49], index - left))
            words = [list(tokens) for tokens, _ in batch]
            if mask_target:
                for sentence, (_, index) in zip(words, batch, strict=True):
                    sentence[index] = self.tokenizer.mask_token
            marked = self.tokenizer(words, is_split_into_words=True, padding=True, truncation=True, max_length=512,
                                    return_tensors="pt")
            ids = []
            for row, (_, index) in enumerate(batch):
                target = [position for position, word in enumerate(marked.word_ids(row)) if word == index]
                if not target:
                    raise ValueError("tokenization lost the target span")
                ids.append(target)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                hidden = self.model(**marked.to(self.device), output_hidden_states=True).hidden_states
            first_layer, last_layer = hidden[len(hidden) // 2].float(), hidden[-1].float()
            result = []
            for index, target in enumerate(ids):
                vectors = torch.stack((first_layer[index, target].mean(dim=0),
                                       last_layer[index, target].mean(dim=0), last_layer[index, 0]))
                result.append(torch.nn.functional.normalize(vectors, dim=-1))
            batches.append(torch.stack(result).cpu())
        return torch.cat(batches)


def pair_features(left, right):
    """Expose matched dimensions without encoding pair order."""
    return torch.cat(((left - right).abs().flatten(1), (left * right).flatten(1), (left * right).sum(dim=-1)), dim=1)


def context_vectors(encoder, occurrences):
    visible = encoder.encode(occurrences)[:, :2].flatten(1)
    masked = encoder.encode(occurrences, mask_target=True)[:, 2]
    return torch.nn.functional.normalize(torch.cat((visible, masked), dim=1), dim=-1)


class ConceptPairHead(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.network = torch.nn.Sequential(torch.nn.Linear(width, 128), torch.nn.LayerNorm(128),
                                           torch.nn.GELU(), torch.nn.Dropout(.15), torch.nn.Linear(128, 1))

    def forward(self, vectors):
        return self.network(vectors).squeeze(-1)
