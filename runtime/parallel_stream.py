"""Transactions for independent input, internal work, and delivered output."""

from dataclasses import dataclass
from math import isfinite
from threading import Lock

import torch
from torch.nn import functional as F

from models.parallel_stream import StreamState


LISTEN, SPEAK, CONTINUE, REVISE, STOP = range(5)
OUTPUT_ACTIONS = (SPEAK, CONTINUE, REVISE)
PORTS = ("text", "audio", "vision")


@dataclass(frozen=True)
class InputPorts:
    text: torch.Tensor | None = None
    audio: torch.Tensor | None = None
    vision: torch.Tensor | None = None
    voice: torch.Tensor | None = None
    elapsed: float = 1.0


@dataclass(frozen=True)
class OutputPorts:
    text: torch.Tensor | None = None
    audio: torch.Tensor | None = None
    vision: torch.Tensor | None = None

    def delivered(self, names):
        return {name: getattr(self, name) for name in names if getattr(self, name) is not None}


@dataclass(frozen=True)
class Proposal:
    session: object
    revision: int
    action: int
    thought: bool
    state: StreamState
    output: OutputPorts


def delta_write(weights, key, value, learning_rate):
    """One explicit gradient step on squared association error."""
    residual = value - (weights @ key.unsqueeze(-1)).squeeze(-1)
    return weights + learning_rate * residual.unsqueeze(-1) * key.unsqueeze(-2)


class OnlineParameters:
    """Bounded fast weights with deterministic revocation of confirmed updates."""

    def __init__(self, model, capacity=256):
        if capacity < 1:
            raise ValueError("memory capacity must be positive")
        self.capacity = capacity
        width = model.config.memory_width
        self.weights = model.empty.new_zeros((width, width), dtype=torch.float32)
        self._confirmed = {}
        self._version = 0

    @property
    def version(self):
        return self._version

    def write(self, identity, key, value, learning_rate):
        if not identity or identity in self._confirmed:
            raise ValueError("expected a new experience identity")
        if len(self._confirmed) >= self.capacity:
            raise BufferError("confirmed experience capacity reached")
        if not 0 < learning_rate <= 1:
            raise ValueError("learning rate must be in (0, 1]")
        width = self.weights.shape[0]
        if key.shape != (width,) or value.shape != (width,):
            raise ValueError("invalid memory coordinate shape")
        key = F.normalize(key.detach().to(self.weights), dim=0).clone()
        value = value.detach().to(self.weights).clone()
        if not torch.isfinite(key).all() or not torch.isfinite(value).all():
            raise ValueError("memory coordinates must be finite")
        self.weights = delta_write(self.weights, key, value, learning_rate)
        self._confirmed[identity] = key, value, learning_rate
        self._version += 1

    def revoke(self, identity):
        if identity not in self._confirmed:
            raise KeyError(identity)
        weights = torch.zeros_like(self.weights)
        for entry, experience in self._confirmed.items():
            if entry != identity:
                weights = delta_write(weights, *experience)
        del self._confirmed[identity]
        self.weights = weights
        self._version += 1


class StreamRuntime:
    """Prefer newly arrived input over speculative delivery computed on an older revision."""

    def __init__(self, model, *, memory_capacity=256):
        if model.config.port_version != 2:
            raise ValueError("load a checkpoint with the four input ports")
        self.model = model.eval()
        self.memory = OnlineParameters(model, memory_capacity)
        self._session = object()
        self._lock = Lock()
        self._revision = 0
        self._state = model.start()
        self.thoughts = 0
        self.commits = 0

    @property
    def state(self):
        return self._state

    @torch.inference_mode()
    def reset_context(self):
        """Clear transient state without removing learned experiences."""
        with self._lock:
            self._state = self.model.start()
            self._revision += 1

    @torch.inference_mode()
    def receive(self, ports):
        if not isfinite(ports.elapsed) or ports.elapsed < 0:
            raise ValueError("elapsed time must be finite and nonnegative")
        if all(getattr(ports, name) is None for name in (*PORTS, "voice")):
            return
        with self._lock:
            self._state = self.model.ingest(self._state, text=ports.text, audio=ports.audio, vision=ports.vision,
                                            voice=ports.voice, elapsed=ports.elapsed)
            self._revision += 1

    @torch.inference_mode()
    def propose(self, *, deliberation=True):
        with self._lock:
            revision, state, memory = self._revision, self._state, self.memory.weights
        initial = self.model.project(state, memory)
        thought = deliberation and bool(self.model.do_think(initial)[0, 0] >= 0)
        if thought:
            state = self.model.deliberate(state, memory)
        prediction = self.model.read_ports(self.model.project(state, memory))
        action = int(prediction["action"].argmax(dim=-1)[0])
        texts = prediction["text"].argmax(dim=-1)
        images = prediction["vision"].reshape(1, 3, self.model.config.image_side, self.model.config.image_side)
        enabled = (prediction["emit"][0] >= 0).tolist() if action in OUTPUT_ACTIONS else [False] * len(PORTS)
        output = OutputPorts(*(value if emit else None for emit, value in zip(enabled, (texts, prediction["audio"], images),
                                                                               strict=True)))
        return Proposal(self._session, revision, action, thought, state, output)

    @torch.inference_mode()
    def commit(self, proposal, *, delivered=PORTS):
        names = tuple(delivered)
        if not set(names) <= set(PORTS):
            raise ValueError("unrecognized output port")
        with self._lock:
            if proposal.session is not self._session or proposal.revision != self._revision:
                return False
            payload = proposal.output.delivered(names)
            state = proposal.state
            if payload:
                state = self.model.commit_output(state, **payload)
                self.commits += 1
            self._state = state
            self._revision += 1
            self.thoughts += int(proposal.thought)
            return True

    @torch.inference_mode()
    def learn(self, identity, token, *, learning_rate=1.0):
        """Write a certified target using the current query and trained coordinates."""
        with self._lock:
            key = self.model.query(self._state)[0]
            value = self.model.memory_value(self.model.tokens(token))[0].float().tanh()
            self.memory.write(identity, key, value, learning_rate)
            self._revision += 1

    @torch.inference_mode()
    def revoke(self, identity):
        with self._lock:
            self.memory.revoke(identity)
            self._revision += 1
