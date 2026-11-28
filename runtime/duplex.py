"""Incremental native PBSLM decoding and an input-priority asynchronous session."""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter
import math

import torch

from models.duplex_lm import AUDIO_SAMPLES, FRAME_SHAPE
from models.duplex_video import DuplexVideoEncoder
from runtime.online_learning import Feedback
from runtime.duplex_tokens import (
    AUDIO, CHINESE, END, ENGLISH, FRAME, INPUT, INTERRUPT, LISTEN, RESUME, REVISE,
    SPECIAL, SPEAK, START, THINK, TICK,
)


ACTIONS = (LISTEN, SPEAK, REVISE, INTERRUPT)
START_SPEECH = (SPEAK, REVISE, RESUME)
ACTION_NAMES = {LISTEN: "listen", SPEAK: "speak", REVISE: "revise", RESUME: "resume", INTERRUPT: "interrupt"}
LANGUAGES = {"en": ENGLISH, "zh": CHINESE}
THINK_EVERY = 6
MAX_INPUT_CHARS = 4096
WATCH_BRIEF = "Watch the screen and keep describing the shape while it moves. If I say stop, pause."


def frame_history(history, frame, width):
    recent = (*history[-(width - 1):], frame)
    first = recent[0] if width > 2 else torch.zeros_like(frame)
    padded = (first,) * (width - len(recent)) + recent
    return recent, torch.stack(padded)


@dataclass(frozen=True)
class Pulse:
    """One timestamped arrival, possibly containing several simultaneous modalities."""

    text: str | None = None
    frame: torch.Tensor | None = None
    audio: torch.Tensor | None = None
    voice: torch.Tensor | None = None

    def snapshot(self):
        if self.text is not None and (not isinstance(self.text, str) or len(self.text) > MAX_INPUT_CHARS):
            raise ValueError(f"text fragment must contain at most {MAX_INPUT_CHARS} characters")
        frame = self.frame
        audio = self.audio
        if frame is not None:
            if frame.shape != FRAME_SHAPE or frame.device.type != "cpu" or frame.dtype != torch.uint8:
                raise ValueError(f"RGB frame must be a CPU uint8 tensor of shape {FRAME_SHAPE}")
            frame = frame.clone()
        for waveform in (audio, self.voice):
            if waveform is None:
                continue
            if waveform.shape != (AUDIO_SAMPLES,) or waveform.device.type != "cpu" or waveform.dtype != torch.float32:
                raise ValueError(f"audio must be a CPU float32 vector of {AUDIO_SAMPLES} samples")
            if not torch.isfinite(waveform).all() or waveform.abs().max() > 1:
                raise ValueError("audio samples must be finite and in [-1, 1]")
        return Pulse(self.text, frame, audio.clone() if audio is not None else None,
                     self.voice.clone() if self.voice is not None else None)

    def channels(self):
        return [name for name in ("text", "frame", "audio", "voice") if getattr(self, name) is not None]

    def wire(self, tokenizer, *, frame_columns=False):
        ids = []
        frames, audio = {}, {}
        if self.frame is not None:
            frames[len(ids)] = self.frame
            ids.extend((FRAME, FRAME, FRAME) if frame_columns else (FRAME,))
        if self.audio is not None:
            audio[len(ids)] = self.audio
            ids.append(AUDIO)
        if self.voice is not None:
            ids.append(INPUT)
            audio[len(ids)] = self.voice
            ids.append(AUDIO)
        if self.text:
            ids.extend((INPUT, *tokenizer.encode(self.text)))
        if not ids:
            ids.append(THINK)
        ids.append(TICK)
        return ids, frames, audio


@dataclass(frozen=True)
class Cursor:
    state: object
    hidden: torch.Tensor
    copy_keys: torch.Tensor | None = None
    copy_ids: torch.Tensor | None = None
    sensor: "Cursor | None" = None
    near_field: tuple[torch.Tensor, ...] = ()
    recent_frames: tuple[torch.Tensor, ...] = ()
    response_context: torch.Tensor | None = None


@dataclass(frozen=True)
class Candidate:
    cursor: Cursor
    text: str
    tokens: int
    ended: bool
    thought: bool = False


class DuplexEngine:
    """Run committed events in order and return immutable candidate states for speculative speech."""

    def __init__(self, model, tokenizer, *, precision="float32", auxiliary_memory=None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        if model.config.vocab != tokenizer.vocab_size:
            raise ValueError("checkpoint and tokenizer vocabularies differ")
        if precision not in ("float32", "float16"):
            raise ValueError("precision must be float32 or float16")
        self.mixed = precision == "float16" and self.device.type == "cuda"
        self.auxiliary_memory = auxiliary_memory
        self.learned_thoughts = model.config.learned_thoughts

    @torch.inference_mode()
    def advance(self, cursor, ids, *, frames=None, audio=None, voice=None, copy_positions=(), sensor=False):
        frames = frames or {}
        audio = audio or {}
        voice = voice or {}
        window = self.model.config.window
        state = cursor.state if cursor is not None else None
        copy_keys = cursor.copy_keys if cursor is not None else None
        copy_ids = cursor.copy_ids if cursor is not None else None

        def media(items, start, stop, *, pixels):
            subset = [(index - start, value) for index, value in items.items() if start <= index < stop]
            if not subset:
                return None
            positions, values = zip(*subset, strict=True)
            positions = torch.tensor(positions, device=self.device)
            values = torch.stack(values).to(self.device)
            values = values.float() / 255.0 if pixels else values
            return positions, values

        with torch.autocast(self.device.type, enabled=self.mixed, dtype=torch.float16):
            for start in range(0, len(ids), window):
                stop = min(start + window, len(ids))
                batch = torch.tensor([ids[start:stop]], device=self.device)
                hidden, state = self.model.encode(
                    batch, state=state, keep_state=True,
                    frames=media(frames, start, stop, pixels=True),
                    audio=media(audio, start, stop, pixels=False),
                    voice=media(voice, start, stop, pixels=False),
                )
                if self.model.copy is not None and not sensor:
                    chunk_keys = self.model.copy.key(hidden)
                    source = torch.tensor([
                        token if index in copy_positions else 0
                        for index, token in enumerate(ids[start:stop], start=start)
                    ], device=self.device)
                    if copy_keys is not None:
                        chunk_keys = torch.cat((copy_keys, chunk_keys), dim=1)
                        source = torch.cat((copy_ids, source))
                    keep = self.model.config.copy_window
                    copy_keys = chunk_keys[:, -keep:, :].clone()
                    copy_ids = source[-keep:].clone()
        return Cursor(state, hidden[:, -1, :].clone(), copy_keys, copy_ids,
                      cursor.sensor if cursor is not None else None,
                      cursor.near_field if cursor is not None else (),
                      cursor.recent_frames if cursor is not None else (),
                      cursor.response_context if cursor is not None else None)

    def initial(self, language):
        ids = [START, LANGUAGES[language]]
        cursor = self.advance(None, ids)
        if self.model.config.sensory_policy:
            return replace(cursor, sensor=self.advance(None, ids, sensor=True))
        return cursor

    def control(self, cursor, action):
        controlled = self.advance(cursor, [action])
        if self.model.config.response_context and action in START_SPEECH:
            controlled = replace(controlled, response_context=controlled.hidden.float())
        elif self.model.config.response_context and action == INTERRUPT:
            controlled = replace(controlled, response_context=None)
        if cursor.sensor is not None:
            return replace(controlled, sensor=self.advance(cursor.sensor, [action], sensor=True))
        return controlled

    @torch.inference_mode()
    def ingest(self, cursor, pulse):
        ids, frames, audio = pulse.wire(self.tokenizer, frame_columns=self.model.config.frame_columns)
        text_start = next((index for index in range(len(ids) - 1, -1, -1) if ids[index] == INPUT), None)
        positions = range(text_start + 1, len(ids) - 1) if pulse.text else ()
        if pulse.frame is not None and (self.model.visual_transition is not None or self.model.temporal_video is not None):
            width = DuplexVideoEncoder.frame_count if self.model.temporal_video is not None else 2
            history, pixels = frame_history(cursor.recent_frames, pulse.frame, width)
            frames[0] = pixels
            cursor = replace(cursor, recent_frames=history)
        near = {}
        if pulse.voice is not None and self.model.near_field is not None:
            windows = (*cursor.near_field[-3:], pulse.voice)
            padded = (torch.zeros_like(pulse.voice),) * (4 - len(windows)) + windows
            near[max(audio)] = torch.cat(padded)
            cursor = replace(cursor, near_field=windows)
        cursor = self.advance(cursor, ids, frames=frames, audio=audio, voice=near, copy_positions=positions)
        if cursor.sensor is None:
            policy = cursor
        else:
            policy = self.advance(cursor.sensor, ids, frames=frames, audio=audio, voice=near, sensor=True)
            cursor = replace(cursor, sensor=policy)
        if self.model.stop_head is None:
            selected = int(self.model.action_head(policy.hidden.float()).argmax(dim=-1))
        elif self.model.stop_head(policy.hidden.float()).item() > 0:
            selected = ACTIONS.index(INTERRUPT)
        else:
            selected = int(self.model.action_head(cursor.hidden.float()).argmax(dim=-1))
        action = ACTIONS[selected]
        return self.control(cursor, action), action

    @torch.inference_mode()
    def scores(self, cursor):
        hidden = self.model.response_features(cursor.hidden.float(), cursor.response_context)
        scores = self.model.logits(hidden)
        if self.model.copy is not None:
            copy_ids = cursor.copy_ids.unsqueeze(0)
            scores = self.model.copy(hidden, scores, cursor.copy_keys.float(), copy_ids, copy_ids != 0)
        return scores

    @torch.inference_mode()
    def candidate(self, cursor, *, thought=False, token_budget, allow_thought=False):
        if thought:
            return Candidate(self.advance(cursor, [THINK]), "", 0, False, thought=True)
        committed = cursor
        decoder = self.tokenizer.stream()
        # Speculate until a complete UTF-8 fragment is visible. Discard the entire
        # proposal if input arrives in that interval.
        for count in range(1, min(token_budget, 8) + 1):
            scores = self.scores(cursor)[0]
            if self.auxiliary_memory is not None:
                scores = self.auxiliary_memory.adjust(cursor.hidden, scores)
            end_score = scores[END].clone()
            thought_score = scores[THINK].clone() if allow_thought and count == 1 else None
            scores[:len(SPECIAL)] = -torch.inf
            scores[END] = end_score
            if thought_score is not None:
                scores[THINK] = thought_score
            token = int(scores.argmax())
            cursor = self.advance(cursor, [token])
            if token == THINK:
                return Candidate(cursor, "", 0, False, thought=True)
            if token == END:
                if count != 1:
                    cursor = self.advance(committed, [END])
                return Candidate(cursor, "", 0, True)
            text = decoder.step(self.tokenizer.tokenizer, token)
            if text and "\ufffd" not in text:
                return Candidate(cursor, text, count, False)
        return Candidate(self.advance(committed, [END]), "", 0, True)


@dataclass(frozen=True)
class Revocation:
    event_id: str
    target_id: str
    source: str


@dataclass(frozen=True)
class Arrival:
    value: Pulse | int | Feedback | Revocation
    sequence: int
    at: float
    future: asyncio.Future


class DuplexSession:
    """Prioritize arrivals and publish candidates only when their input revision is current."""

    def __init__(self, engine, *, language="en", max_tokens=64, queue_limit=64, think_every=THINK_EVERY,
                 journal_limit=2048, on_output=None, on_event=None, ledger=None, output_interval=0.0,
                 output_ready=None):
        if language not in LANGUAGES or min(max_tokens, queue_limit, journal_limit) < 1 or think_every < 0:
            raise ValueError("invalid native duplex session configuration")
        self.engine = engine
        self.ledger = ledger
        self.language = language
        self.max_tokens = max_tokens
        self.think_every = think_every
        if not math.isfinite(output_interval) or output_interval < 0:
            raise ValueError("output interval must be a finite nonnegative time")
        self.on_output = on_output
        self.on_event = on_event
        self.output_interval = output_interval
        self.output_ready = output_ready
        self._output_at = 0.0
        self._speech_epoch = 0
        self.queue = asyncio.Queue(maxsize=queue_limit)
        self.journal = deque(maxlen=journal_limit)
        self._next = 0
        self._revision = 0
        self._cursor = None
        self._speaking = False
        self._thought_due = False
        self._tokens = 0
        self._thought_interval_tokens = 0
        self._consecutive_thoughts = 0
        self._idle = asyncio.Event()
        self._changed = asyncio.Event()
        self._wakeup = asyncio.Event()
        self._closing = False
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pbs-duplex")
        self._task = asyncio.create_task(self._serve())

    @property
    def busy(self):
        return not self._idle.is_set()

    def _enqueue(self, value):
        if self._closing or self._task.done():
            raise RuntimeError("duplex session is closed")
        future = asyncio.get_running_loop().create_future()
        arrival = Arrival(value, self._next, perf_counter(), future)
        self.queue.put_nowait(arrival)
        self._next += 1
        self._idle.clear()
        self._wakeup.set()
        if self.on_event is not None:
            self._record("input_received", sequence=arrival.sequence, received_at=arrival.at)
        return future

    def submit(self, pulse):
        return self._enqueue(pulse.snapshot())

    def feedback(self, feedback):
        if self.ledger is None or not isinstance(feedback, (Feedback, Revocation)):
            raise ValueError("a configured native memory and a typed feedback operation are required")
        return self._enqueue(feedback)

    def interrupt(self):
        return self._enqueue(INTERRUPT)

    def resume(self):
        return self._enqueue(RESUME)

    def _record(self, kind, **details):
        item = {"kind": kind, "at": perf_counter(), "revision": self._revision, **details}
        self.journal.append(item)
        self._changed.set()
        if self.on_event is not None:
            self.on_event(item)
        return item

    async def _call(self, operation):
        return await asyncio.get_running_loop().run_in_executor(self._worker, operation)

    def _apply_action(self, action):
        was_speaking = self._speaking
        if action in (*START_SPEECH, INTERRUPT):
            self._speech_epoch += 1
            self._output_at = 0.0
        if action in START_SPEECH:
            self._speaking = True
            self._tokens = 0
            self._thought_interval_tokens = 0
            self._consecutive_thoughts = 0
            self._thought_due = False
        elif action == INTERRUPT:
            self._speaking = False
            self._thought_due = False
        return was_speaking

    async def _arrive(self, arrival):
        try:
            if isinstance(arrival.value, (Feedback, Revocation)):
                value = arrival.value
                if isinstance(value, Feedback):
                    receipt = await self._call(lambda: self.ledger.apply(value))
                else:
                    receipt = await self._call(lambda: self.ledger.revoke(
                        value.event_id, target_id=value.target_id, source=value.source,
                    ))
                self._revision += 1
                was_speaking = self._speaking
                action = None
                update = getattr(self.engine, "feedback_committed", None)
                if update is not None:
                    self._cursor, action = await self._call(lambda: update(self._cursor, receipt))
                    self._apply_action(action)
                item = self._record("feedback_committed", sequence=arrival.sequence, received_at=arrival.at,
                                    receipt=receipt, during_speech=was_speaking,
                                    speech_epoch=self._speech_epoch,
                                    **({"action": ACTION_NAMES[action]} if action is not None else {}))
                if not arrival.future.done():
                    arrival.future.set_result(item)
                return
            if isinstance(arrival.value, Pulse):
                self._cursor, action = await self._call(lambda: self.engine.ingest(self._cursor, arrival.value))
            else:
                action = arrival.value
                self._cursor = await self._call(lambda: self.engine.control(self._cursor, action))
            self._revision += 1
            was_speaking = self._apply_action(action)
            item = self._record("input_processed", sequence=arrival.sequence, received_at=arrival.at,
                                action=ACTION_NAMES[action], during_speech=was_speaking,
                                speech_epoch=self._speech_epoch,
                                channels=arrival.value.channels() if isinstance(arrival.value, Pulse) else [],
                                position=self._cursor.state.position)
            if not arrival.future.done():
                arrival.future.set_result(item)
        except Exception as exc:
            self._speaking = False
            self._thought_due = False
            self._speech_epoch += 1
            self._record("input_failed", sequence=arrival.sequence, error=f"{type(exc).__name__}: {exc}",
                         speech_epoch=self._speech_epoch)
            if not arrival.future.done():
                arrival.future.set_exception(exc)
        finally:
            self.queue.task_done()

    async def _emit(self):
        sequence = self._next
        started_at = perf_counter()
        learned = getattr(self.engine, "learned_thoughts", False)
        options = {"thought": self._thought_due and not learned, "token_budget": self.max_tokens - self._tokens}
        if learned:
            options["allow_thought"] = bool(self.think_every) and self._consecutive_thoughts < 2
        candidate = await self._call(lambda: self.engine.candidate(self._cursor, **options))
        if self._closing or sequence != self._next:
            self._record("candidate_discarded", started_at=started_at, blocked_by_sequence=sequence)
            return
        self._cursor = candidate.cursor
        if candidate.thought:
            self._consecutive_thoughts += 1
            self._thought_due = False
            self._thought_interval_tokens = 0
            self._record("thought_step", started_at=started_at, position=self._cursor.state.position)
        if candidate.text:
            self._consecutive_thoughts = 0
            self._tokens += candidate.tokens
            self._thought_interval_tokens += candidate.tokens
            self._thought_due = 0 < self.think_every <= self._thought_interval_tokens
            self._output_at = perf_counter() + self.output_interval
            item = self._record("output_committed", text=candidate.text, started_at=started_at,
                                speech_epoch=self._speech_epoch,
                                position=self._cursor.state.position)
            if self.on_output is not None:
                self.on_output(item)
        if candidate.ended or self._tokens >= self.max_tokens:
            self._speaking = False
            self._record("speech_ended", speech_epoch=self._speech_epoch,
                         reason="end_token" if candidate.ended else "token_limit")

    def wake_output(self):
        """Wake the scheduler after the output sink releases capacity."""
        self._wakeup.set()

    async def _serve(self):
        try:
            self._cursor = await self._call(lambda: self.engine.initial(self.language))
            while True:
                self._wakeup.clear()
                if not self.queue.empty():
                    await self._arrive(self.queue.get_nowait())
                    continue
                if self._closing:
                    break
                timeout = None
                if self._speaking:
                    if self.output_ready is None or self.output_ready():
                        timeout = self._output_at - perf_counter()
                        if timeout <= 0:
                            await self._emit()
                            continue
                else:
                    self._idle.set()
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=timeout)
                except TimeoutError:
                    continue
        finally:
            self._idle.set()
            self._changed.set()
            while not self.queue.empty():
                item = self.queue.get_nowait()
                self.queue.task_done()
                if not item.future.done():
                    item.future.set_exception(RuntimeError("duplex worker stopped"))

    async def wait_event(self, predicate, *, timeout=60):
        async def wait():
            while True:
                for item in self.journal:
                    if predicate(item):
                        return item
                if self._task.done():
                    await self._task
                    raise RuntimeError("duplex worker stopped")
                self._changed.clear()
                await self._changed.wait()

        return await asyncio.wait_for(wait(), timeout)

    async def flush(self, *, timeout=60):
        await asyncio.wait_for(self._idle.wait(), timeout)
        if self._task.done():
            await self._task

    async def close(self):
        if not self._closing:
            self._closing = True
            self._wakeup.set()
        try:
            await self._task
        finally:
            await asyncio.to_thread(self._worker.shutdown, cancel_futures=True)
