"""An optional small offline question–passage relevance control."""

import torch


class PassageReranker:
    def __init__(self, directory, *, device="cpu"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True).eval().to(device)
        self.device = device
        if device == "cuda":
            self.model.half()
        self.parameters = sum(parameter.numel() for parameter in self.model.parameters())
        if self.model.config.num_labels != 1:
            raise ValueError("passage ranker must expose one relevance score")

    @torch.inference_mode()
    def rank(self, question, passages, limit):
        scored = []
        for first in range(0, len(passages), 16):
            batch = passages[first:first + 16]
            inputs = self.tokenizer([question] * len(batch), [row["text"] for row in batch], padding=True,
                                    truncation=True, max_length=384, return_tensors="pt")
            logits = self.model(**{name: value.to(self.device) for name, value in inputs.items()}).logits.float().flatten().tolist()
            scored.extend((score, passage) for score, passage in zip(logits, batch, strict=True))
        scored.sort(key=lambda pair: -pair[0])
        return [{**passage, "relevance_logit": score} for score, passage in scored[:limit]]
