"""Issue causal playback blocks and feed only acknowledged speech into the model."""

from dataclasses import dataclass, replace
from itertools import count
from threading import Lock

import torch

from runtime.parallel_stream import CONTINUE, REVISE, SPEAK, STOP, OutputPorts


@dataclass(frozen=True)
class AudioBlock:
    sequence: int
    pcm: torch.Tensor


class DuplexPlayback:
    """A bounded output queue for an independently advancing audio sink.

    One admitted block can be in flight. New input holds the remaining blocks until
    the model decides whether to continue. In-flight blocks can still be acknowledged.
    """

    def __init__(self, stream, codec):
        self.stream = stream
        self.codec = codec
        self._lock = Lock()
        self._sequences = count()
        self._frames = None
        self._played = 0
        self._credited = 0
        self._in_flight = None
        self._cancelled = False
        self._waiting = False
        self._stop_pending = False
        self._microphone_paused = False
        cfg = codec.codec.config
        self._sample_count = cfg.samples
        self._frames_per_output = codec.samples // cfg.samples
        self._feature_count = codec.width // self._frames_per_output
        device = codec.codec.basis.device
        self._silence = codec.encode(torch.zeros(1, codec.samples, device=device))
        if codec.width != stream.model.config.audio_bins:
            raise ValueError("audio codec and stream port have different dimensions")

    def receive(self, ports, *, stop_probe=None):
        with self._lock:
            self._waiting = True
            self.stream.receive(ports)
            if ports.text is not None:
                self._microphone_paused = False
            confirmed_stop = bool(stop_probe()) if stop_probe is not None else False
            self._stop_pending |= confirmed_stop
            self._credit()
            return confirmed_stop

    def compute(self):
        return self.stream.compute()

    def propose(self, *, deliberation=True):
        proposal = self.stream.propose(deliberation=deliberation)
        with self._lock:
            if self._stop_pending:
                return replace(proposal, action=STOP, output=OutputPorts())
            if self._microphone_paused:
                return replace(proposal, output=replace(proposal.output, audio=None))
            return proposal

    def offer(self, proposal, *, delivered=()):
        """Accept an output only after the text/image sink chooses its ports."""
        if not set(delivered) <= {"text", "vision"}:
            raise ValueError("audio delivery requires playback acknowledgments")
        with self._lock:
            if self._stop_pending and proposal.action != STOP:
                return False
            if self._microphone_paused and proposal.output.audio is not None:
                return False
            if proposal.action != CONTINUE and self._in_flight is not None:
                return False
            if not self.stream.commit(proposal, delivered=delivered):
                return False
            self._waiting = False
            if proposal.action == STOP:
                self._microphone_paused |= self._stop_pending
                self._stop_pending = False
            if proposal.action != CONTINUE:
                self._settle()
            if proposal.output.audio is not None and proposal.action in (SPEAK, CONTINUE, REVISE):
                if self._frames is None:
                    self._start(proposal.output.audio)
            return True

    def _start(self, audio):
        features = audio.detach().clone()
        self._frames = (features, self.codec.decode(features))
        self._cancelled = False

    def next_block(self):
        """Return at most one new block at a physical playback boundary."""
        with self._lock:
            if self._frames is None or self._waiting or self._cancelled or self._in_flight is not None:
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
                if self._waiting:
                    self._credit()
            else:
                self._cancelled = True
            if self._cancelled or self._played == self._frames_per_output:
                self._settle()
            return True

    def _credit(self):
        if self._frames is None or self._played == self._credited:
            return
        features, _ = self._frames
        first = self._credited * self._feature_count
        last = self._played * self._feature_count
        delivered = self._silence.clone()
        delivered[:, first:last] = features[:, first:last]
        self.stream.acknowledge_audio(delivered)
        self._credited = self._played

    def _settle(self):
        self._credit()
        self._frames = None
        self._played = 0
        self._credited = 0
