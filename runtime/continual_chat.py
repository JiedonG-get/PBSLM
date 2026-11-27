"""Continuous text interaction with a frozen policy and an online answer adapter."""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from unicodedata import normalize

from .continuous import ContinuousRunner
from .online_learning import Feedback, question_messages


ROUTE_INSTRUCTION = (
    "Classify the incoming text for a conversation that stays open between turns. "
    "Output exactly one label: SPEAK for a new direct request, REVISE for a confirmed change "
    "that changes the answer to the active question, LISTEN otherwise. Unrelated details, "
    "unconfirmed guesses and repetitions are LISTEN. When there is no active question, "
    "only a new direct request merits SPEAK. Apply the same rules in every language."
)
REPAIR_INSTRUCTION = (
    "Continue an ongoing conversation in the user's language. The previous answer was already "
    "delivered. Compare its answer to the current answer. When it changed, explicitly correct "
    "the old claim and give the current answer in one short sentence. Preserve any still valid "
    "claims. If it has not changed, output exactly LISTEN. Do not restart the conversation."
)


def _messages(instruction, content):
    return [{"role": "system", "content": instruction}, {"role": "user", "content": content}]


@dataclass(frozen=True)
class _Turn:
    question: str
    slot: str | None
    output_start: int


@dataclass
class _Submission:
    sequence: int
    at: float
    operation: str
    value: object
    slot: str | None
    done: asyncio.Future


class ContinuousLearningChat:
    """Accept input without waiting for training or generation.

    Every awaited admission gets a receipt. While any admitted input is waiting
    for a relevance decision, candidate output is held at the delivery boundary.
    The same serial worker owns model calls and learning updates.
    """

    def __init__(self, learner, *, queue_limit=32, journal_limit=2048, answer_tokens=48):
        if type(queue_limit) is not int or queue_limit < 1:
            raise ValueError("positive input queue limit required")
        if type(answer_tokens) is not int or not 1 <= answer_tokens <= 256:
            raise ValueError("answer token budget must be in 1..256")
        self.learner = learner
        self.answer_tokens = answer_tokens
        self.runner = ContinuousRunner(self, max_committed_chars=4096, rolling_output=True,
                                       journal_limit=journal_limit)
        self.inputs = deque(maxlen=16)
        self.model_calls = deque(maxlen=journal_limit)
        self.admissions = deque(maxlen=journal_limit)
        self._turn = None
        self._next_sequence = 0
        self._accepting = True
        self._queue = asyncio.Queue(maxsize=queue_limit)
        self._delivery_allowed = asyncio.Event()
        self._delivery_allowed.set()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="continual-chat")
        self._consumer = asyncio.create_task(self._admit_inputs())

    @staticmethod
    def _text(value):
        if not isinstance(value, str) or not value.strip() or len(value) > 1000:
            raise ValueError("input must contain 1..1000 text characters")
        return value

    def _submit(self, operation, value, slot=None):
        if not self._accepting:
            raise RuntimeError("conversation is closed")
        done = asyncio.get_running_loop().create_future()
        item = _Submission(self._next_sequence, perf_counter(), operation, value, slot, done)
        self._queue.put_nowait(item)
        self._next_sequence += 1
        self._delivery_allowed.clear()
        return done

    def receive(self, text):
        """Let the frozen model route an ordinary incoming text event."""
        return self._submit("route", self._text(text))

    def ask(self, text, *, slot=None):
        if slot is not None:
            self._text(slot)
        return self._submit("speak", self._text(text), slot)

    def feedback(self, feedback):
        if not isinstance(feedback, Feedback):
            raise TypeError("Feedback required")
        for value in (feedback.event_id, feedback.slot, feedback.question, feedback.answer, feedback.source):
            self._text(value)
        return self._submit("apply", feedback)

    def revoke(self, event_id, *, target_id, source):
        return self._submit("revoke", tuple(map(self._text, (event_id, target_id, source))))

    def interrupt(self):
        return self._submit("interrupt", "External interruption")

    async def flush(self, *, timeout=90):
        async def wait():
            await self._queue.join()
            await self.runner.wait_idle(timeout=None)
        await asyncio.wait_for(wait(), timeout)

    async def close(self):
        if not self._accepting:
            return
        self._accepting = False
        await self._queue.join()
        self._consumer.cancel()
        await asyncio.gather(self._consumer, return_exceptions=True)
        try:
            await self.runner.close()
        finally:
            await asyncio.to_thread(self._worker.shutdown, cancel_futures=True)

    async def _model_call(self, purpose, messages, *, max_new_tokens, identity):
        generate = self.learner.generate if purpose == "answer" else self.learner.generate_frozen

        def invoke():
            started = perf_counter()
            answer, metrics = generate(messages, max_new_tokens=max_new_tokens)
            self.model_calls.append({
                "purpose": purpose, "identity": identity, "messages": messages, "answer": answer,
                "started_at": started, "finished_at": perf_counter(), **metrics,
            })
            return answer.strip()

        return await asyncio.get_running_loop().run_in_executor(self._worker, invoke)

    async def _classify(self, text, sequence):
        current = self._turn.question if self._turn is not None else "(none)"
        history = "\n".join(self.inputs)[-1800:]
        messages = _messages(
            ROUTE_INSTRUCTION,
            f"Active question: {current}\nRecent observations: {history}\nIncoming text: {text}",
        )
        prediction = await self._model_call("route", messages, max_new_tokens=12, identity=sequence)
        label = normalize("NFKC", prediction).rstrip(".。").upper()
        if label == "REVISE" and self._turn is None:
            return "listen"
        if label not in {"LISTEN", "SPEAK", "REVISE"}:
            return "interrupt"
        return label.lower()

    async def _feedback_route(self, item):
        if item.operation == "apply":
            operation = partial(self.learner.apply, item.value)
        else:
            event_id, target_id, source = item.value
            operation = partial(self.learner.revoke, event_id, target_id=target_id, source=source)
        receipt = await asyncio.get_running_loop().run_in_executor(self._worker, operation)
        if (self._turn is None or receipt["replayed"]
                or receipt["before_sha256"] == receipt["adapter_sha256"]):
            route = "listen"
        elif self._turn.slot is None:
            route = "interrupt"
        else:
            route = "revise" if self._turn.slot == receipt["slot"] else "listen"
        return route, receipt

    async def _admit(self, item):
        route, receipt = item.operation, None
        text = item.value
        policy_error = None
        if item.operation == "route":
            try:
                route = await self._classify(text, item.sequence)
            except Exception as exc:
                route = "interrupt"
                policy_error = f"{type(exc).__name__}: {exc}"
            if route != "speak":
                self.inputs.append(text)
        elif item.operation in ("apply", "revoke"):
            route, receipt = await self._feedback_route(item)
            text = f"Confirmed feedback {item.operation} at adapter version {receipt['version']}"

        if route == "speak":
            self._turn = _Turn(text, item.slot, self.runner.committed_end_offset)
        if route in ("speak", "revise"):
            evidence = "\n".join(self.inputs)[-1800:]
            context = (self._turn, evidence)
            revision = await self.runner.observe(text, context=context)
        elif route == "interrupt":
            revision = await self.runner.observe(text, should_respond=False)
        else:
            revision = await self.runner.observe_background(
                text, relevance_assertion="input policy selected listening",
            )
        admission = {
            "sequence": item.sequence, "operation": item.operation, "route": route,
            "revision": revision, "received_at": item.at, "decided_at": perf_counter(),
            "feedback": receipt, "policy_error": policy_error,
        }
        self.admissions.append(admission)
        return admission

    async def _admit_inputs(self):
        while True:
            item = await self._queue.get()
            try:
                result = await self._admit(item)
                if not item.done.done():
                    item.done.set_result(result)
            except Exception as exc:
                if not item.done.done():
                    item.done.set_exception(exc)
            finally:
                self._queue.task_done()
                if self._queue.empty():
                    self._delivery_allowed.set()

    async def generate(self, request):
        turn, evidence = request.context
        offset = max(0, turn.output_start - request.committed_prefix_offset)
        previous = request.committed_prefix[offset:].strip()
        answer = await self._model_call(
            "answer", question_messages(turn.question, evidence), max_new_tokens=self.answer_tokens,
            identity=request.revision,
        )
        await self._delivery_allowed.wait()
        if not answer:
            return
        if previous:
            messages = _messages(
                REPAIR_INSTRUCTION,
                f"Question: {turn.question}\nPrevious delivered answer:\n{previous[-1200:]}\n"
                f"Current answer:\n{answer}",
            )
            answer = await self._model_call(
                "repair", messages, max_new_tokens=self.answer_tokens, identity=request.revision,
            )
            await self._delivery_allowed.wait()
        if answer and answer.rstrip(".。").upper() != "LISTEN":
            yield answer + "\n"
