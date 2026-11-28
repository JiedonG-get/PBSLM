"""Local microphone input and bounded, interruptible speech rendering."""

import asyncio
from collections import deque
from contextlib import nullcontext
from io import BytesIO
from time import perf_counter
import wave

import torch

from models.duplex_lm import AUDIO_SAMPLES, SAMPLE_RATE
from runtime.duplex import Pulse


PLAYBACK_RATE = 22050
PLAYBACK_BLOCK = 441
MAX_BUFFERED_UTTERANCES = 4


async def microphone(session, device):
    import sounddevice

    loop = asyncio.get_running_loop()
    windows = asyncio.Queue(maxsize=4)

    def offer(samples):
        if windows.full():
            windows.get_nowait()
        windows.put_nowait(samples)

    def captured(samples, frames, timing, status):
        loop.call_soon_threadsafe(offer, samples[:, 0].copy())

    with sounddevice.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device,
        blocksize=AUDIO_SAMPLES, callback=captured,
    ):
        while True:
            samples = await windows.get()
            await session.submit(Pulse(voice=torch.from_numpy(samples).clamp(-1, 1)))


class SpeechRenderer:
    """Render short text spans via eSpeak and fence future PCM at a speech revision."""

    def __init__(self, language, *, wav=None, speaker=False, device=None, executable="espeak-ng", on_audio=None):
        self.voice = "cmn" if language == "zh" else "en"
        self.wav = wav
        self.speaker = speaker
        self.device = device
        self.executable = executable
        self.epoch = 0
        self.pending = deque()
        self.fragment = ""
        self.changed = asyncio.Event()
        self.admissions = set()
        self.input_decided = asyncio.Event()
        self.input_decided.set()
        self.closed = False
        self.events = deque(maxlen=2048)
        self.overflows = 0
        self.wav_origin = None
        self.on_capacity_change = None
        self.on_audio = on_audio
        self._active_epoch = None
        self.task = asyncio.create_task(self._run())
        self.task.add_done_callback(self._notify_capacity)

    def _notify_capacity(self, _task=None):
        if self.on_capacity_change is not None:
            self.on_capacity_change()

    def can_accept(self):
        if self.task.done():
            self.task.result()
            return False
        # Leave room for a completed word, punctuation and the final fragment.
        return len(self.pending) < MAX_BUFFERED_UTTERANCES - 2

    @property
    def busy(self):
        return bool(self.pending or self.fragment or self._active_epoch is not None)

    def _schedule(self):
        phrase, self.fragment = self.fragment.strip(), ""
        if not phrase:
            return
        if len(self.pending) >= MAX_BUFFERED_UTTERANCES:
            self.overflows += 1
            self.events.append({"kind": "speech_buffer_full", "at": perf_counter(), "epoch": self.epoch})
            return
        self.pending.append((self.epoch, phrase))
        self.changed.set()

    def observe(self, event):
        kind = event["kind"]
        if kind == "input_received":
            self.admissions.add(event["sequence"])
            self.input_decided.clear()
            return
        if kind in ("input_processed", "feedback_committed", "input_failed"):
            self.admissions.discard(event["sequence"])
            if not self.admissions:
                self.input_decided.set()
        epoch = event.get("speech_epoch")
        if epoch is None:
            return
        if epoch != self.epoch:
            self.epoch = epoch
            self.pending.clear()
            self.fragment = ""
            self.events.append({"kind": "speech_revision", "at": perf_counter(), "epoch": epoch})
        if kind == "output_committed":
            text = event["text"]
            if self.voice != "cmn" and text[:1].isspace() and len(self.fragment.strip()) >= 5:
                self._schedule()
            self.fragment += text
            if (self.fragment.endswith((".", "!", "?", ",", "。", "！", "？", "，", "\n"))
                    or (len(self.fragment) >= 8 and (self.voice == "cmn" or self.fragment[-1:].isspace()))
                    or len(self.fragment) >= 36):
                self._schedule()
        elif kind == "speech_ended":
            self._schedule()

    async def _synthesize(self, phrase):
        process = await asyncio.create_subprocess_exec(
            self.executable, "--stdout", "--stdin", "-v", self.voice, "-z",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            data, error = await asyncio.wait_for(process.communicate(phrase.encode()), timeout=4)
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise
        if process.returncode:
            raise RuntimeError(error.decode(errors="replace").strip() or "voice synthesis failed")
        with wave.open(BytesIO(data), "rb") as reader:
            if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (PLAYBACK_RATE, 1, 2):
                raise ValueError("voice renderer requires 22.05 kHz mono 16-bit PCM")
            return reader.readframes(reader.getnframes())

    async def _run(self):
        if self.speaker:
            import sounddevice

            device = sounddevice.RawOutputStream(
                samplerate=PLAYBACK_RATE, channels=1, dtype="int16", blocksize=PLAYBACK_BLOCK,
                device=self.device, latency="low",
            )
        else:
            device = nullcontext()
        with device as speaker, self.wav.open("xb") if self.wav else nullcontext() as stream:
            writer = wave.open(stream, "wb") if stream is not None else nullcontext()
            with writer as recording:
                recorded_samples = 0
                if recording is not None:
                    self.wav_origin = perf_counter()
                    recording.setparams((1, 2, PLAYBACK_RATE, 0, "NONE", "not compressed"))
                while self.pending or not self.closed:
                    if not self.pending:
                        self.changed.clear()
                        await self.changed.wait()
                        continue
                    epoch, phrase = self.pending.popleft()
                    self._active_epoch = epoch
                    self._notify_capacity()
                    pcm = await self._synthesize(phrase)
                    emitted = 0
                    blocks = []
                    for offset in range(0, len(pcm), 2 * PLAYBACK_BLOCK):
                        await self.input_decided.wait()
                        if epoch != self.epoch:
                            break
                        part = pcm[offset:offset + 2 * PLAYBACK_BLOCK]
                        start = perf_counter()
                        end = start + len(part) / (2 * PLAYBACK_RATE)
                        if not emitted:
                            self.events.append({"kind": "audio_started", "at": start,
                                                "epoch": epoch, "phrase": phrase})
                        if speaker is not None:
                            await asyncio.to_thread(speaker.write, part)
                        else:
                            await asyncio.sleep(len(part) / (2 * PLAYBACK_RATE))
                        if recording is not None:
                            target = round((start - self.wav_origin) * PLAYBACK_RATE)
                            gap = max(0, target - recorded_samples)
                            # Keep real pauses in the exported WAV without allocating
                            # a long unbroken silence buffer.
                            for offset in range(0, gap, PLAYBACK_RATE):
                                recording.writeframesraw(b"\0\0" * min(PLAYBACK_RATE, gap - offset))
                            recording.writeframesraw(part)
                            recorded_samples += gap + len(part) // 2
                        emitted += len(part)
                        blocks.append([start, end])
                        if self.on_audio is not None:
                            self.on_audio({"kind": "audio_block_completed", "at": perf_counter(),
                                           "epoch": epoch, "samples": len(part) // 2})
                    finished = {"kind": "audio_finished", "at": perf_counter(), "epoch": epoch,
                                "phrase": phrase, "blocks": blocks, "emitted_bytes": emitted,
                                "interrupted": emitted != len(pcm)}
                    self.events.append(finished)
                    if self.on_audio is not None:
                        self.on_audio(finished)
                    self._active_epoch = None

    async def close(self, *, drain=True):
        self.closed = True
        self.input_decided.set()
        if drain:
            self._schedule()
        else:
            self.fragment = ""
            self.pending.clear()
            self.epoch += 1
        self.changed.set()
        await self.task
