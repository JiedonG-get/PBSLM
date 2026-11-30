"""Score a concept definition against its marked occurrence."""

import torch
from transformers import AutoModel, AutoTokenizer

from models.file_hash import file_sha256
from models.graph_relation_encoder import BGE_WEIGHTS


def mark(tokens, index):
    context = tokens[max(0, index - 40):index]
    after = tokens[index + 1:index + 41]
    return " ".join((*context, "[unused1]", tokens[index], "[unused2]", *after))


class GlossRanker(torch.nn.Module):
    def __init__(self, directory, device, train_layers):
        super().__init__()
        if file_sha256(directory / "model.safetensors") != BGE_WEIGHTS:
            raise ValueError("the ranker requires the pinned English BGE encoder")
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(directory, local_files_only=True)
        self.scorer = torch.nn.Linear(self.encoder.config.hidden_size, 1)
        self.device = torch.device(device)
        self.encoder.requires_grad_(False)
        if train_layers:
            for layer in self.encoder.encoder.layer[-train_layers:]:
                layer.requires_grad_(True)
        self.to(device)

    def forward(self, contexts, glosses):
        batch = self.tokenizer(contexts, glosses, truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            output = self.encoder(**batch.to(self.device)).last_hidden_state[:, 0, :]
            scores = self.scorer(output)
        return scores.float().squeeze(-1)

    @classmethod
    def restore(cls, directory, checkpoint, device):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["format"] != "pbslm.concept_gloss_ranker.v1" or state["encoder_sha256"] != BGE_WEIGHTS:
            raise ValueError("gloss ranker does not match the pinned encoder")
        model = cls(directory, device, state["train_layers"])
        expected = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
        if set(expected) != set(state["parameters"]):
            raise ValueError("the gloss ranker checkpoint has incomplete weights")
        with torch.no_grad():
            for name, tensor in expected.items():
                tensor.copy_(state["parameters"][name])
        return model.eval()


def share_frozen_stem(base, adapted):
    if base.config.hidden_size != adapted.config.hidden_size or len(base.encoder.layer) != len(adapted.encoder.layer):
        raise ValueError("base and adapted encoders have different shapes")
    shared = [("embeddings", base.embeddings, adapted.embeddings)]
    shared.extend((index, original, updated) for index, (original, updated) in
                  enumerate(zip(base.encoder.layer, adapted.encoder.layer, strict=True))
                  if not any(parameter.requires_grad for parameter in updated.parameters()))
    for name, left, right in shared:
        if not all(torch.equal(a, b) for a, b in zip(left.parameters(), right.parameters(), strict=True)):
            raise ValueError("frozen weights differ from the base")
        if name == "embeddings":
            adapted.embeddings = left
        else:
            adapted.encoder.layer[name] = left
    return [name for name, _, _ in shared]
