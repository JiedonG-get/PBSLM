"""Run native PBSLM with streamed text and optional local video or audio input."""

import argparse
from collections import deque
import asyncio
from contextlib import closing
from dataclasses import replace
import json
import math
import shutil
from pathlib import Path
import sys
from time import perf_counter

from models.duplex_lm import AUDIO_SAMPLES, SAMPLE_RATE, file_sha256, load_checkpoint
from runtime.duplex import WATCH_BRIEF, DuplexEngine, DuplexSession, Pulse, Revocation
from runtime.duplex_media import media_pulses
from runtime.duplex_memory import NativeMemory
from runtime.duplex_tokens import DuplexTokenizer
from runtime.duplex_voice import SpeechRenderer, microphone
from runtime.online_learning import Feedback, OnlineLearningSession


class MediaInputs:
    """Keep movie soundtrack and near-field speech distinct at a common input clock."""

    def __init__(self, session):
        self.session = session
        self.frame = None
        self.audio = deque(maxlen=4)
        self.voice = deque(maxlen=4)
        self.overruns = 0
        self.task = asyncio.create_task(self._pump())

    async def submit(self, pulse):
        if pulse.frame is not None:
            self.frame = pulse.frame
        for queue, window in ((self.audio, pulse.audio), (self.voice, pulse.voice)):
            if window is not None:
                self.overruns += len(queue) == queue.maxlen
                queue.append(window)

    async def _flush(self):
        if self.frame is None and not self.audio and not self.voice:
            return
        pulse = Pulse(
            frame=self.frame, audio=self.audio.popleft() if self.audio else None,
            voice=self.voice.popleft() if self.voice else None,
        )
        self.frame = None
        await self.session.submit(pulse)

    async def _pump(self):
        step = AUDIO_SAMPLES / SAMPLE_RATE
        deadline = perf_counter()
        while True:
            deadline += step
            await asyncio.sleep(max(0, deadline - perf_counter()))
            await self._flush()

    async def close(self, *, drain=True):
        self.task.cancel()
        result, = await asyncio.gather(self.task, return_exceptions=True)
        if isinstance(result, Exception):
            raise result
        if drain:
            while self.frame is not None or self.audio or self.voice:
                await self._flush()


async def play(session, path, speed, *, voice=False, delay=0.0):
    began = perf_counter() + delay
    origin = None
    with closing(media_pulses(path)) as decoded:
        while True:
            read = asyncio.create_task(asyncio.to_thread(next, decoded, None))
            try:
                payload = await asyncio.shield(read)
            except asyncio.CancelledError:
                await read
                raise
            if payload is None:
                return
            at, pulse = payload
            if origin is None:
                origin = at
            remaining = began + (at - origin) / speed - perf_counter()
            if remaining > 0:
                await asyncio.sleep(remaining)
            if voice:
                if pulse.audio is not None:
                    await session.submit(replace(pulse, voice=pulse.audio, audio=None, frame=None))
            else:
                await session.submit(pulse)


async def serve(engine, args, ledger, *, trace_identity=None):
    def display(item):
        print(item["text"], end="", flush=True)

    spoken = args.speak or args.voice_wav is not None
    renderer = SpeechRenderer(args.language, wav=args.voice_wav, speaker=args.speak,
                              executable=args.espeak,
                              on_audio=getattr(engine, "acknowledge_audio", None)) if spoken else None

    def observe(event):
        if hasattr(engine, "observe_event"):
            engine.observe_event(event)
        if renderer is not None:
            renderer.observe(event)

    session = DuplexSession(engine, language=args.language, on_output=display, ledger=ledger,
                            on_event=observe,
                            output_interval=args.output_interval,
                            output_ready=renderer.can_accept if renderer else None)
    if renderer is not None:
        renderer.on_capacity_change = session.wake_output
    mix = bool(args.media is not None and (args.microphone is not None or args.voice_file is not None))
    tracks = MediaInputs(session) if mix else session
    tick = None
    playback = []
    mic = None
    quitting = False

    async def idle():
        while True:
            await asyncio.sleep(args.idle_seconds)
            if not session.busy:
                await session.submit(Pulse())

    try:
        if args.initial is not None:
            await session.submit(Pulse(text=args.initial))
        if args.idle_seconds:
            tick = asyncio.create_task(idle())
        if args.media is not None:
            playback.append(asyncio.create_task(play(tracks, args.media, args.speed)))
        if args.voice_file is not None:
            playback.append(asyncio.create_task(play(
                tracks, args.voice_file, 1.0, voice=True, delay=args.voice_delay,
            )))
        if args.microphone is not None:
            mic = asyncio.create_task(microphone(tracks, args.microphone or None))
        if not args.media_only:
            while line := await asyncio.to_thread(sys.stdin.readline):
                value = line.rstrip("\r\n")
                if value == "/quit":
                    quitting = True
                    break
                if value == "/wait":
                    await session.flush()
                elif value == "/interrupt":
                    await session.interrupt()
                elif value == "/resume":
                    await session.resume()
                elif value.startswith(("/feedback ", "/revoke ")):
                    command, _, payload = value.partition(" ")
                    operation = Feedback if command == "/feedback" else Revocation
                    try:
                        receipt = await session.feedback(operation(**json.loads(payload)))
                    except (ValueError, TypeError) as exc:
                        print(str(exc), file=sys.stderr, flush=True)
                    else:
                        update = receipt["receipt"]
                        status = "Concept write deferred" if update.get("deferred") else f"Memory revision {update['version']}"
                        print(status, file=sys.stderr, flush=True)
                elif value == "/tick":
                    await session.submit(Pulse())
                elif value:
                    await session.submit(Pulse(text=value))
        if not quitting:
            await asyncio.gather(*playback)
        if tick is not None:
            tick.cancel()
        if mic is not None and not mic.done():
            mic.cancel()
            await asyncio.gather(mic, return_exceptions=True)
        if mix:
            await tracks.close(drain=not quitting)
        await session.flush()
    finally:
        tasks = [task for task in (tick, mic, *playback) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        failures = await asyncio.gather(*tasks, return_exceptions=True)
        try:
            if mix and not tracks.task.done():
                await tracks.close(drain=False)
        finally:
            try:
                await session.close()
            finally:
                if renderer is not None:
                    await renderer.close(drain=not quitting)
        if args.trace:
            if trace_identity is None:
                trace_identity = {"checkpoint_sha256": file_sha256(args.checkpoint)}
            with args.trace.open("x", encoding="utf-8") as stream:
                json.dump({
                    **trace_identity, "events": list(session.journal),
                    "audio_playback": list(renderer.events) if renderer else [],
                    "voice_wav_origin": renderer.wav_origin if renderer else None,
                    "speech_buffer_overflows": renderer.overflows if renderer else 0,
                    "media_input_overruns": tracks.overruns if mix else 0,
                    "engine_trace": list(getattr(engine, "trace", ())),
                },
                          stream, indent=2, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
        for failure in failures:
            if isinstance(failure, Exception):
                raise failure
    if sys.stdout.isatty():
        print(flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/duplex_bpe8k.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--media", type=Path)
    parser.add_argument("--media-only", action="store_true")
    topic = parser.add_mutually_exclusive_group()
    topic.add_argument("--initial")
    topic.add_argument("--watch-together", action="store_true")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--idle-seconds", type=float, default=0.0)
    parser.add_argument("--voice-file", type=Path)
    parser.add_argument("--voice-delay", type=float, default=0.0)
    parser.add_argument("--microphone", nargs="?", const="")
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--voice-wav", type=Path)
    parser.add_argument("--espeak", default="espeak-ng")
    parser.add_argument("--output-interval", type=float)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--memory", type=Path)
    args = parser.parse_args()
    if args.watch_together:
        if args.language != "en":
            parser.error("the learned watch-together mode currently uses English")
        args.initial = WATCH_BRIEF
    if args.media_only and args.media is None and args.voice_file is None:
        parser.error("--media-only requires a media or voice file")
    if any(path is not None and path.exists() for path in (args.trace, args.voice_wav)):
        parser.error("provide new paths for trace and WAV output")
    if not math.isfinite(args.voice_delay) or args.voice_delay < 0:
        parser.error("invalid voice input delay")
    if args.output_interval is None:
        args.output_interval = 0.16 if args.speak or args.voice_wav else 0.0
    if not math.isfinite(args.output_interval) or args.output_interval < 0:
        parser.error("invalid output pacing")
    if (args.speak or args.voice_wav) and not shutil.which(args.espeak):
        parser.error("voice rendering requires eSpeak NG")
    if args.microphone is not None or args.speak:
        try:
            import sounddevice
        except (ImportError, OSError):
            parser.error("microphone and speaker mode require python-sounddevice and PortAudio")
    if args.microphone and args.microphone.isdecimal():
        args.microphone = int(args.microphone)
    if not math.isfinite(args.speed) or not math.isfinite(args.idle_seconds) or args.speed <= 0 or args.idle_seconds < 0:
        parser.error("invalid media speed or idle interval")
    if args.media is not None or args.voice_file is not None:
        try:
            import av
        except ImportError:
            parser.error("media playback requires PyAV")
    model, checkpoint = load_checkpoint(args.checkpoint, args.tokenizer)
    if checkpoint["stage"] != "interaction":
        parser.error("an interaction checkpoint is required")
    model.to(args.device)
    tokenizer = DuplexTokenizer.load(args.tokenizer)
    precision = "float16" if args.device == "cuda" else "float32"
    memory = ledger = None
    if args.memory is not None:
        args.memory.parent.mkdir(parents=True, exist_ok=True)
        memory = NativeMemory(model, tokenizer, args.checkpoint, precision=precision)
        ledger = OnlineLearningSession(memory, args.memory)
    engine = DuplexEngine(model, tokenizer, precision=precision, auxiliary_memory=memory)
    try:
        asyncio.run(serve(engine, args, ledger))
    finally:
        if ledger is not None:
            ledger.close()


if __name__ == "__main__":
    main()
