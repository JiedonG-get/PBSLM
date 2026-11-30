"""Learn causal fast-weight coordinates on arbitrary language streams."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "pbslm.online_language_memory.v1"


@dataclass(frozen=True)
class LanguageMemoryState:
    trunk: tuple
    weights: torch.Tensor
    previous_key: torch.Tensor | None = None

    def detach(self):
        return LanguageMemoryState(tuple(item.detach() for item in self.trunk), self.weights.detach(),
                                   self.previous_key.detach() if self.previous_key is not None else None)


class OnlineLanguageMemory(nn.Module):
    def __init__(self, backbone, *, key_width=32, value_width=32):
        super().__init__()
        if min(key_width, value_width) < 1:
            raise ValueError("memory coordinate widths must be positive")
        self.backbone = backbone.eval().requires_grad_(False)
        self.key_width, self.value_width = key_width, value_width
        width = backbone.config.width
        self.key = nn.Linear(width, key_width, bias=False)
        self.value = nn.Linear(width, value_width, bias=False)
        self.read = nn.Linear(value_width, width, bias=False)
        self.update_rate = nn.Linear(width, 1)
        self.read_rate = nn.Linear(width, 1)
        nn.init.constant_(self.read_rate.bias, -2.)
        nn.init.normal_(self.read.weight, std=.01)

    def initial(self, batch):
        weights = self.key.weight.new_zeros(batch, self.value_width, self.key_width)
        return LanguageMemoryState((), weights)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, tokens, state=None, *, mode="normal", quantized=False):
        if mode not in ("normal", "off", "shuffled"):
            raise ValueError("unsupported language-memory control")
        state = self.initial(len(tokens)) if state is None else state
        device = tokens.device.type
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            embeddings = self.backbone.tokens(tokens)
            hidden, trunk = self.backbone.encode(embeddings, state.trunk)
        hidden, embeddings = hidden.float(), embeddings.float()
        keys = F.normalize(self.key(hidden), dim=-1)
        values = self.value(embeddings).tanh()
        update_rates = self.update_rate(hidden).sigmoid()
        read_rates = self.read_rate(hidden).sigmoid()
        outputs = []
        weights, previous = state.weights, state.previous_key
        for index in range(tokens.size(1)):
            if previous is not None and mode != "off":
                target = values[:, index]
                if mode == "shuffled":
                    # Rotate only the current observed value across independent streams.
                    target = target.roll(1, dims=0)
                predicted = (weights @ previous[..., None]).squeeze(-1)
                delta = update_rates[:, index] * (target - predicted)
                weights = weights + delta[..., None] * previous[:, None, :]
                if quantized:
                    scale = weights.detach().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
                    packed = (weights / scale).round().clamp(-127, 127) * scale
                    weights = weights + (packed - weights).detach()
            query = keys[:, index]
            response = (weights @ query[..., None]).squeeze(-1)
            addition = read_rates[:, index] * self.read(response) if mode != "off" else torch.zeros_like(hidden[:, index])
            outputs.append(hidden[:, index] + addition)
            previous = query
        combined = torch.stack(outputs, dim=1)
        logits = self.backbone.token_logits(combined.to(self.backbone.tokens.weight.dtype))
        return logits, LanguageMemoryState(trunk, weights, previous)

    def memory_parameters(self):
        return (parameter for name, parameter in self.named_parameters() if not name.startswith("backbone."))

    def memory_state_dict(self):
        return {name: tensor for name, tensor in self.state_dict().items() if not name.startswith("backbone.")}
