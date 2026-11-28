"""Persist certified updates to the recurrent model's learned memory coordinates."""

import hashlib

import numpy as np
import torch

from runtime.parallel_stream import delta_write


class StreamFeedback:
    """Adapter for the existing transactional ledger.

    The ledger retains source and input history for audit and exact revoke.
    Runtime predictions read the learned tensor directly.
    """

    def __init__(self, model, tokenizer, checkpoint_sha256, *, token_limit=128):
        if model.config.port_version != 2 or token_limit < 1:
            raise ValueError("a four-port model and positive token limit are required")
        if len(checkpoint_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in checkpoint_sha256):
            raise ValueError("expected the source checkpoint SHA-256")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.token_limit = token_limit
        width = model.config.memory_width
        self.weights = model.empty.new_zeros((width, width), dtype=torch.float32)
        identity = f"pbslm.parallel.feedback.v1:{checkpoint_sha256}:{token_limit}"
        self.fingerprint = hashlib.sha256(identity.encode()).hexdigest()

    def checkpoint(self):
        return self.weights.detach().cpu().numpy().astype("<f4", copy=False).tobytes()

    def restore(self, raw):
        if len(raw) != self.weights.numel() * self.weights.element_size():
            raise ValueError("invalid feedback snapshot size")
        tensor = torch.from_numpy(np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True))
        tensor = tensor.reshape_as(self.weights).to(self.weights.device)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("invalid feedback snapshot values")
        self.weights = tensor

    @torch.inference_mode()
    def fit(self, records):
        destination = self.weights.device
        current = torch.zeros_like(self.weights)
        tokens = 0
        for record in records:
            question = self.tokenizer.encode(record.question)
            answer = self.tokenizer.encode(record.answer)
            if not 0 < len(question) <= self.token_limit or len(answer) != 1:
                raise ValueError("the first feedback prototype requires a nonempty prompt and one answer token")
            state = self.model.start()
            for token in question:
                state = self.model.ingest(state, text=torch.tensor([token], device=destination))
            key = self.model.query(state)[0]
            value = self.model.memory_value(self.model.tokens(torch.tensor(answer, device=destination)))[0].float().tanh()
            current = delta_write(current, key, value, 1.)
            tokens += len(question)
        if not bool(torch.isfinite(current).all()):
            raise FloatingPointError("memory optimization produced invalid weights")
        self.weights = current
        return {"updates": len(records), "prompt_tokens": tokens}
