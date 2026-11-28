"""Decode local media into timestamped RGB frames and mono waveform windows."""

from collections import deque
import heapq
from itertools import count

import numpy as np
import torch

from models.duplex_lm import AUDIO_SAMPLES, FRAME_SHAPE, SAMPLE_RATE
from runtime.duplex import Pulse


def media_pulses(path, *, frames_per_second=4.0):
    if not 0 < frames_per_second <= 30:
        raise ValueError("frame rate must be in (0, 30]")
    import av

    period = 1.0 / frames_per_second
    with av.open(str(path)) as container:
        video = list(container.streams.video[:1])
        audio = list(container.streams.audio[:1])
        if not video and not audio:
            raise ValueError("media file has no audio or video stream")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        audio_parts = deque()
        audio_length = 0
        audio_origin = None
        audio_total = 0
        last_video = float("-inf")
        pending = []
        sequence = count()
        latest = float("-inf")
        last_emitted = float("-inf")

        def add(at, pulse):
            nonlocal latest
            latest = max(latest, at)
            heapq.heappush(pending, (at, next(sequence), pulse))

        def sound(converted):
            nonlocal audio_origin, audio_total, audio_length
            if audio_origin is None:
                audio_origin = float(converted.time) if converted.time is not None else 0.0
            wave = converted.to_ndarray().reshape(-1).astype(np.float32, copy=False)
            audio_parts.append(wave)
            audio_length += len(wave)
            while audio_length >= AUDIO_SAMPLES:
                remaining = AUDIO_SAMPLES
                chunks = []
                while remaining:
                    chunk = audio_parts.popleft()
                    if remaining < len(chunk):
                        audio_parts.appendleft(chunk[remaining:])
                    used = min(remaining, len(chunk))
                    chunks.append(chunk[:used])
                    remaining -= used
                audio_length -= AUDIO_SAMPLES
                audio_total += AUDIO_SAMPLES
                window = np.concatenate(chunks).clip(-1, 1)
                add(audio_origin + audio_total / SAMPLE_RATE, Pulse(audio=torch.from_numpy(window)))

        for packet in container.demux(*(video + audio)):
            for frame in packet.decode():
                if isinstance(frame, av.VideoFrame):
                    at = float(frame.time) if frame.time is not None else max(0.0, last_video + period)
                    if at < last_video + period - 1e-9:
                        continue
                    _, height, width = FRAME_SHAPE
                    image = frame.to_ndarray(format="rgb24", width=width, height=height)
                    add(at, Pulse(frame=torch.from_numpy(image.transpose(2, 0, 1).copy())))
                    last_video = at
                else:
                    for converted in resampler.resample(frame):
                        sound(converted)
                # Containers can interleave audio and video out of presentation order.
                while pending and pending[0][0] <= latest - 0.75:
                    at, _, pulse = heapq.heappop(pending)
                    last_emitted = max(last_emitted, at)
                    yield last_emitted, pulse
        if audio:
            for converted in resampler.resample(None):
                sound(converted)
        if audio_length:
            last = np.concatenate(tuple(audio_parts))
            window = np.pad(last, (0, AUDIO_SAMPLES - len(last))).clip(-1, 1)
            add(audio_origin + (audio_total + audio_length) / SAMPLE_RATE, Pulse(audio=torch.from_numpy(window)))
        while pending:
            at, _, pulse = heapq.heappop(pending)
            last_emitted = max(last_emitted, at)
            yield last_emitted, pulse
