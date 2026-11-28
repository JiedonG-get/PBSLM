"""Native PBSLM with bounded, parallel recurrent state and independent ports."""

from dataclasses import dataclass
from math import log

import torch
from torch import nn
from torch.nn import functional as F


CHECKPOINT_FORMAT = "pbslm.parallel_stream.checkpoint.v1"


@dataclass(frozen=True)
class StreamConfig:
    vocab: int
    width: int = 384
    depth: int = 6
    window: int = 192
    image_side: int = 16
    audio_bins: int = 32
    memory_width: int = 96
    port_version: int = 1
    idle_dynamics: bool = False
    microphone_context: int = 0

    def __post_init__(self):
        if min(self.vocab, self.width, self.depth, self.window, self.audio_bins, self.memory_width) < 1:
            raise ValueError("stream dimensions must be positive")
        if self.image_side < 4 or self.image_side % 4:
            raise ValueError("image side must be a positive multiple of four")
        if self.port_version not in (1, 2):
            raise ValueError("unsupported stream port version")
        if not 0 <= self.microphone_context <= 32 or (self.microphone_context and self.port_version != 2):
            raise ValueError("microphone context requires a speech input port and at most 32 events")


class StateBlock(nn.Module):
    """Diagonal dynamics with parallel training and a constant-sized stream state."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.drive = nn.Linear(width, 2 * width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.RMSNorm(width)
        self.ff = nn.Linear(width, 6 * width, bias=False)
        self.ff_out = nn.Linear(3 * width, width, bias=False)
        half_lives = torch.logspace(1.0, 10.0, width, base=2.0)
        rates = (log(2) / half_lives - .0002) / .4998
        self.rate = nn.Parameter(rates.logit())

    def decay(self):
        return .0002 + .4998 * self.rate.float().sigmoid()

    def forward(self, x, initial=None, *, elapsed=None):
        drive, gate = self.drive(self.norm(x)).chunk(2, dim=-1)
        target = drive.float().tanh()
        decay = self.decay()
        if initial is None:
            initial = target.new_zeros((len(target), target.shape[-1]))
        else:
            initial = initial.to(target.dtype)
        if elapsed is not None:
            if x.size(1) != 1:
                raise ValueError("elapsed time is supported for individual updates")
            mix = -torch.expm1(-decay * elapsed)
            states = torch.lerp(initial, target[:, 0], mix)[:, None]
        elif x.size(1) == 1:
            states = torch.lerp(initial, target[:, 0], -torch.expm1(-decay))[:, None]
        else:
            states = []
            prev = initial
            for chunk in target.split(32, dim=1):
                positions = torch.arange(1, chunk.size(1) + 1, device=x.device)
                power = torch.exp(-positions[:, None] * decay)
                updates = (-torch.expm1(-decay)) * chunk / power
                output = (prev[:, None] + updates.cumsum(dim=1)) * power
                states.append(output)
                prev = output[:, -1]
            states = torch.cat(states, dim=1)
        x = x + self.mix((states * gate.float().sigmoid()).to(x.dtype))
        active, scale = self.ff(self.ff_norm(x)).chunk(2, dim=-1)
        x = x + self.ff_out(F.silu(active) * scale)
        return x, states[:, -1]


@dataclass(frozen=True)
class StreamState:
    layers: tuple[torch.Tensor, ...]
    perception: torch.Tensor
    reasoning: torch.Tensor
    delivered: torch.Tensor
    microphone: torch.Tensor | None = None


class StreamModel(nn.Module):
    """The language weights used for both batched pretraining and live streams."""

    checkpoint_format = CHECKPOINT_FORMAT

    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.width
        self.tokens = nn.Embedding(config.vocab, d)
        nn.init.normal_(self.tokens.weight, std=.025)
        self.blocks = nn.ModuleList(StateBlock(d) for _ in range(config.depth))
        self.norm = nn.RMSNorm(d)
        self.empty = nn.Parameter(torch.zeros(d))
        self.port_gain = nn.Parameter(torch.zeros(config.port_version + 2))
        self.vision = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=4), nn.SiLU(), nn.Flatten(start_dim=1),
            nn.Linear(16 * (config.image_side // 4) ** 2, d),
        )
        self.audio = nn.Linear(config.audio_bins, d, bias=False)
        self.voice = nn.Linear(config.audio_bins, d, bias=False) if config.port_version == 2 else None
        self.think = nn.GRUCell(3 * d, d)
        self.commit = nn.GRUCell(d, d)
        self.context = nn.Linear(3 * d, d, bias=False)
        self.action = nn.Linear(d, 5)
        self.interruption = None
        if config.microphone_context:
            microphone_size = config.microphone_context * config.audio_bins
            self.interruption = nn.Sequential(
                nn.Linear(microphone_size, 64), nn.RMSNorm(64), nn.SiLU(), nn.Linear(64, 1),
            )
        self.emit = nn.Linear(d, 3) if config.port_version == 2 else None
        self.do_think = nn.Linear(d, 1)
        self.audio_out = nn.Linear(d, config.audio_bins)
        self.image_out = nn.Linear(d, 3 * config.image_side ** 2)
        self.memory_key = nn.Linear(d, config.memory_width, bias=False)
        self.memory_out = nn.Linear(config.memory_width, d, bias=False)
        self.memory_value = nn.Linear(d, config.memory_width, bias=False) if config.port_version == 2 else None

    def encode(self, embeddings, state=(), *, elapsed=None):
        x = embeddings
        results = []
        for index, layer in enumerate(self.blocks):
            x, carry = layer(x, state[index] if state else None, elapsed=elapsed)
            results.append(carry)
        return self.norm(x), tuple(results)

    def token_logits(self, hidden):
        packed_projection = getattr(self.tokens, "project", None)
        if packed_projection is not None:
            return packed_projection(hidden)
        return F.linear(hidden, self.tokens.weight)

    def language(self, tokens, state=()):
        hidden, state = self.encode(self.tokens(tokens), state)
        return self.token_logits(hidden), state

    def start(self, batch=1):
        zeros = self.empty.new_zeros((batch, self.config.width))
        microphone = None
        if self.config.microphone_context:
            microphone = zeros.new_zeros((batch, self.config.microphone_context, self.config.audio_bins))
        return StreamState(tuple(zeros.float().clone() for _ in self.blocks), zeros, zeros, zeros, microphone)

    def ingest(self, state, *, text=None, audio=None, vision=None, voice=None, present=None, elapsed=1.0):
        batch = len(state.perception)
        encoded = self.empty.expand(batch, -1)
        scales = 2 * self.port_gain.sigmoid()
        for index, (source, port) in enumerate(zip((text, audio, vision, voice),
                                                   (self.tokens, self.audio, self.vision, self.voice), strict=True)):
            if source is not None:
                if port is None:
                    raise ValueError("this checkpoint does not provide a microphone port")
                value = scales[index] * port(source if index == 0 else source.to(encoded.dtype))
                encoded = encoded + (value if present is None else value * present[:, index:index + 1])
        hidden, carry = self.encode(encoded[:, None], state.layers, elapsed=elapsed)
        microphone = state.microphone
        if microphone is not None:
            event = torch.zeros_like(microphone[:, -1]) if voice is None else voice.to(microphone.dtype)
            if present is not None:
                event = event * present[:, 3:4]
            microphone = torch.cat((microphone[:, 1:], event[:, None]), dim=1)
        return StreamState(carry, hidden[:, 0], state.reasoning, state.delivered, microphone)

    def query(self, state):
        return F.normalize(self.memory_key(state.perception + state.reasoning).float(), dim=-1)

    def retrieve(self, state, memory):
        if memory is None:
            return torch.zeros_like(state.perception)
        query = self.query(state)
        value = (memory @ query.unsqueeze(-1)).squeeze(-1)
        return self.memory_out(value.to(state.perception.dtype))

    def deliberate(self, state, memory=None):
        evidence = self.retrieve(state, memory)
        features = torch.cat((state.perception, state.delivered, evidence), dim=-1)
        reasoning = self.think(features, state.reasoning)
        return StreamState(state.layers, state.perception, reasoning, state.delivered, state.microphone)

    def project(self, state, memory=None):
        evidence = self.retrieve(state, memory)
        related = torch.cat((state.reasoning, state.delivered, evidence), dim=-1)
        return self.norm(state.perception + self.context(related))

    def commit_output(self, state, *, text=None, audio=None, vision=None, present=None):
        change = torch.zeros_like(state.delivered)
        for index, (source, port) in enumerate(zip((text, audio, vision),
                                                   (self.tokens, self.audio, self.vision), strict=True)):
            if source is not None:
                value = port(source if index == 0 else source.to(change.dtype))
                change = change + (value if present is None else value * present[:, index:index + 1])
        delivered = self.commit(change, state.delivered)
        if present is not None:
            delivered = torch.where(present.any(dim=-1, keepdim=True), delivered, state.delivered)
        return StreamState(state.layers, state.perception, state.reasoning, delivered, state.microphone)

    def read_state(self, state, memory=None):
        results = self.read_ports(self.project(state, memory))
        if self.interruption is not None:
            evidence = self.interruption(state.microphone.flatten(1))
            normal, stop = results["action"][..., :-1], results["action"][..., -1:]
            results["action"] = torch.cat((normal, stop + evidence), dim=-1)
            results["interruption"] = evidence.squeeze(-1)
        return results

    def read_ports(self, features):
        return {
            "text": self.token_logits(features),
            "audio": self.audio_out(features).tanh(),
            "vision": self.image_out(features).sigmoid(),
            "action": self.action(features),
            "emit": self.emit(features) if self.emit is not None else None,
            "think": self.do_think(features).squeeze(-1),
        }
