"""Issue causal playback blocks and feed only acknowledged speech into the model."""

from dataclasses import dataclass
from itertools import count
from threading import Lock

import torch

from runtime.parallel_stream import REVISE, STOP


@dataclass(frozen=True)
class AudioBlock:
    sequence: int
    pcm: torch.Tensor


class DuplexPlayback:
    """A bounded output queue for an independently advancing audio sink.

    One admitted block can be in flight. An input cancels the remaining speculative
    blocks. The in-flight block can still be acknowledged in arrival order.
    """

    def __init__(self, stream, codec):
        self.stream = stream
        self.codec = codec
        self._lock = Lock()
        self._sequences = count()
        self._frames = None
        self._played = 0
        self._in_flight = None
        self._cancelled = False
        cfg = codec.codec.config
        self._sample_count = cfg.samples
        self._frames_per_output = codec.samples // cfg.samples
        self._feature_count = codec.width // self._frames_per_output
        device = codec.codec.basis.device
        self._silence = codec.encode(torch.zeros(1, codec.samples, device=device))
        if codec.width != stream.model.config.audio_bins:
            raise ValueError("audio codec and stream port have different dimensions")

    def receive(self, ports):
        with self._lock:
            self._cancelled = True
            if self._in_flight is None:
                self._settle()
            self.stream.receive(ports)

    def compute(self):
        return self.stream.compute()

    def propose(self, *, deliberation=True):
        return self.stream.propose(deliberation=deliberation)

    def offer(self, proposal, *, delivered=()):
        """Accept an output only after the text/image sink chooses its ports."""
        if not set(delivered) <= {"text", "vision"}:
            raise ValueError("audio delivery requires playback acknowledgments")
        with self._lock:
            if self._frames is not None and proposal.action not in (STOP, REVISE):
                return False
            if not self.stream.commit(proposal, delivered=delivered):
                return False
            if proposal.action in (STOP, REVISE):
                self._cancelled = True
                if self._in_flight is None:
                    self._settle()
            if proposal.output.audio is not None and self._frames is None:
                features = proposal.output.audio.detach().clone()
                pcm = self.codec.decode(features)
                self._frames = (features, pcm)
                self._cancelled = False
            return True

    def next_block(self):
        """Return at most one new block at a physical playback boundary."""
        with self._lock:
            if self._frames is None or self._cancelled or self._in_flight is not None:
                return None
            _, pcm = self._frames
            begin = self._played * self._sample_count
            self._in_flight = AudioBlock(next(self._sequences), pcm[0, begin:begin + self._sample_count].clone())
            return self._in_flight

    def acknowledge(self, sequence, *, played=True):
        """Record whether an issued block completed playback."""
        with self._lock:
            if self._in_flight is None or self._in_flight.sequence != sequence:
                return False
            self._in_flight = None
            if played:
                self._played += 1
            else:
                self._cancelled = True
            if self._cancelled or self._played == self._frames_per_output:
                self._settle()
            return True

    def _settle(self):
        if self._frames is not None and self._played:
            features, _ = self._frames
            boundary = self._played * self._feature_count
            audibly_delivered = torch.cat((features[:, :boundary], self._silence[:, boundary:]), dim=-1)
            self.stream.acknowledge_audio(audibly_delivered)
        self._frames = None
        self._played = 0
