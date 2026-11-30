"""A discrete knowledge interpreter on the native input-priority duplex scheduler."""

from collections import deque
from dataclasses import dataclass, replace
import re
from threading import RLock

import torch

from runtime.coded_memory import slot_for
from runtime.duplex import Candidate
from runtime.duplex_tokens import INTERRUPT, LISTEN, RESUME, REVISE, SPEAK
from training.train_duplex_acoustic import CLASSES


@dataclass(frozen=True)
class Position:
    position: int = 0


@dataclass(frozen=True)
class CodeCursor:
    state: Position = Position()
    language: str = "en"
    question: str | None = None
    address: tuple | None = None
    value: int | str | None = None
    words: tuple[str, ...] = ()
    offset: int = 0
    knowledge_version: int = 0
    near_field: tuple = ()
    paused: bool = False


class CodedDuplexEngine:
    learned_thoughts = False

    def __init__(self, ledger, *, acoustic=None, stop_threshold=.995):
        if not 0 <= stop_threshold <= 2:
            raise ValueError("invalid acoustic confidence threshold")
        self.ledger = ledger
        self.adapter = ledger.adapter
        self.acoustic = acoustic
        self.stop_threshold = stop_threshold
        self._lock = RLock()
        self._current = None
        self._utterances = {}
        self._heard = {}
        self.delivered_samples = 0
        self.trace = deque(maxlen=4096)

    def initial(self, language):
        return CodeCursor(language=language, knowledge_version=self.ledger.version)

    def _read(self, question):
        answer, metrics = self.ledger.generate([], question=question, expected_version=self.ledger.version)
        value = int(answer) if answer.isdecimal() else None
        return value, metrics.get("address")

    def _plan(self, cursor, question, *, correction=False):
        value, address = self._read(question)
        if cursor.language == "zh":
            text = f"登记的编号是 {value}。" if value is not None else "这项记录目前不确定。"
        else:
            text = f"The recorded code is {value}." if value is not None else "The requested record is currently unknown."
        if correction:
            if cursor.language == "zh":
                text = f"更正刚才的记录，{text}"
            else:
                text = f"The record has been corrected. {text}"
        planned = replace(cursor, state=Position(cursor.state.position + 1), question=question,
                          value=value, address=address, words=tuple(re.findall(r"\s*\S+", text)), offset=0,
                          knowledge_version=self.ledger.version, paused=False)
        with self._lock:
            self._current = planned
        return planned

    @torch.inference_mode()
    def ingest(self, cursor, pulse):
        action = LISTEN
        if pulse.voice is not None:
            near = (*cursor.near_field[-3:], pulse.voice)
            cursor = replace(cursor, near_field=near)
            if self.acoustic is not None:
                device = next(self.acoustic.parameters()).device
                padded = (torch.zeros_like(pulse.voice),) * (4 - len(near)) + near
                _, logits = self.acoustic(torch.cat(padded)[None].to(device))
                if logits.size(-1) == 1:
                    stop = float(logits.sigmoid()[0, 0])
                else:
                    stop = float(logits.float().softmax(-1)[0, CLASSES.index("stop")])
                self.trace.append({"kind": "acoustic_stop", "probability": stop,
                                   "threshold": self.stop_threshold, "knowledge_version": self.ledger.version})
                if stop >= self.stop_threshold:
                    action = INTERRUPT
                    cursor = replace(cursor, paused=True)
        if pulse.text:
            cursor = self._plan(cursor, pulse.text)
            action = SPEAK
        return replace(cursor, state=Position(cursor.state.position + 1)), action

    def control(self, cursor, action):
        offset = cursor.offset
        if action == RESUME:
            with self._lock:
                latest = next(reversed(self._utterances), None)
                prior = self._utterances.get(latest)
                heard = self._heard.get(latest, "").split()
            offset = 0
            if prior is not None and prior[:3] == (cursor.address, cursor.value, cursor.words):
                offset = prior[3]
                for expected, completed in zip(cursor.words[offset:], heard):
                    if expected.strip() != completed:
                        break
                    offset += 1
        controlled = replace(cursor, state=Position(cursor.state.position + 1), offset=offset,
                             paused=action == INTERRUPT)
        with self._lock:
            self._current = controlled
        return controlled

    def feedback_committed(self, cursor, receipt):
        related = cursor.question is not None and cursor.address is not None and receipt["slot"] == slot_for(*cursor.address)
        if related and not receipt["replayed"]:
            planned = self._plan(cursor, cursor.question, correction=True)
            return replace(planned, paused=cursor.paused), LISTEN if cursor.paused else REVISE
        return replace(cursor, knowledge_version=self.ledger.version), LISTEN

    def candidate(self, cursor, *, thought=False, token_budget, allow_thought=False):
        self.ledger.require_current()
        if cursor.knowledge_version != self.ledger.version:
            raise RuntimeError("knowledge changed before output proposal")
        state = Position(cursor.state.position + 1)
        if thought:
            self.trace.append({"kind": "checked_reasoning", "knowledge_version": cursor.knowledge_version,
                               "delivered_samples": self.delivered_samples})
            return Candidate(replace(cursor, state=state), "", 0, False, thought=True)
        if cursor.offset >= len(cursor.words):
            return Candidate(replace(cursor, state=state), "", 0, True)
        text = cursor.words[cursor.offset]
        advanced = replace(cursor, state=state, offset=cursor.offset + 1)
        return Candidate(advanced, text, 1, advanced.offset >= len(advanced.words))

    def observe_event(self, event):
        if event["kind"] in ("input_processed", "feedback_committed") and event.get("action") in ("speak", "revise", "resume"):
            with self._lock:
                if self._current is not None:
                    self._utterances[event["speech_epoch"]] = (self._current.address, self._current.value,
                                                               self._current.words, self._current.offset)
                    self._utterances = dict(list(self._utterances.items())[-64:])

    def acknowledge_audio(self, event):
        with self._lock:
            if event["kind"] == "audio_block_completed":
                self.delivered_samples += event["samples"]
                return
            if event["kind"] == "audio_finished" and not event["interrupted"]:
                epoch = event["epoch"]
                self._heard[epoch] = self._heard.get(epoch, "") + " " + event["phrase"]
                self._heard = dict(list(self._heard.items())[-64:])
                address, value, _, _ = self._utterances.get(epoch, (None, None, (), 0))
                boundary = "[0-9]" if isinstance(value, int) else r"\w"
                spoken_value = value is not None and re.search(
                    rf"(?<!{boundary}){re.escape(str(value))}(?!{boundary})", self._heard[epoch]
                ) is not None
                self.trace.append({"kind": "heard_phrase", "epoch": epoch, "phrase": event["phrase"],
                                   "address": address, "value": value if spoken_value else None,
                                   "delivered_samples": self.delivered_samples})
