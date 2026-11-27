"""Continuous text interaction with a frozen policy and an online answer adapter."""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from dataclasses import dataclass
from functools import partial
from threading import Event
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


def _claim_text(value):
    return " ".join(normalize("NFKC", value).casefold().split()).rstrip(".。")


@dataclass
class _Turn:
    question: str
    slot: str | None
    output_start: int
    last_delivery: str = ""
    last_claim: str | None = None


@dataclass(frozen=True)
class _Response:
    turn: _Turn
    evidence: str
    feedback: dict | None
    resume: bool = False


def _confirmed_delivery(turn, confirmed):
    """Render a typed replacement, using the latest committed claim to avoid repetition."""
    chinese = any("\u3400" <= char <= "\u9fff" for char in turn.question)
    if confirmed is None:
        if turn.last_delivery and turn.last_claim is None:
            return ""
        if turn.last_delivery:
            return ("更正：我撤回上一条回答，目前没有已确认的替代答案。" if chinese
                    else "Correction: I withdraw my previous answer. I don't have a confirmed replacement.")
        return "目前没有已确认的答案。" if chinese else "I don't have a confirmed answer."
    if not turn.last_delivery:
        return confirmed
    if turn.last_claim is not None and _claim_text(turn.last_claim) == _claim_text(confirmed):
        return ""
    return (f"更正：此前的回答作废，目前已确认的答案是{confirmed}。" if chinese
            else f"Correction: I withdraw my previous answer. The confirmed answer is {confirmed}.")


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

    def __init__(self, learner, *, queue_limit=32, journal_limit=2048, answer_tokens=48,
                 stream_answers=False):
        if type(queue_limit) is not int or queue_limit < 1:
            raise ValueError("positive input queue limit required")
        if type(answer_tokens) is not int or not 1 <= answer_tokens <= 256:
            raise ValueError("answer token budget must be in 1..256")
        if stream_answers and not learner.supports_streaming:
            raise ValueError("the learner does not support answer streaming")
        self.learner = learner
        self.answer_tokens = answer_tokens
        self.stream_answers = stream_answers
        self.runner = ContinuousRunner(self, max_committed_chars=4096, rolling_output=True,
                                       journal_limit=journal_limit)
        self.inputs = deque(maxlen=16)
        self.model_calls = deque(maxlen=journal_limit)
        self.admissions = deque(maxlen=journal_limit)
        self.deliveries = deque(maxlen=journal_limit)
        self._turn = None
        self._next_sequence = 0
        self._accepting = True
        self._queue = asyncio.Queue(maxsize=queue_limit)
        self._delivery_allowed = asyncio.Event()
        self._delivery_allowed.set()
        self._active_generation_stop = None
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
        # Explicit controls supersede the current stream even while an earlier input
        # is waiting for a policy decision on the same inference worker.
        if operation in ("speak", "interrupt", "resume") and self._active_generation_stop is not None:
            self._active_generation_stop.set()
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

    def resume(self):
        return self._submit("resume", "External resume")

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

    async def _model_call(self, purpose, messages, *, max_new_tokens, identity, question=None):
        def invoke():
            started = perf_counter()
            if purpose == "answer":
                answer, metrics = self.learner.generate(
                    messages, max_new_tokens=max_new_tokens, question=question,
                )
            else:
                answer, metrics = self.learner.generate_frozen(messages, max_new_tokens=max_new_tokens)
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
            event_id = item.value.event_id
            operation = partial(self.learner.apply, item.value)
        else:
            event_id, target_id, source = item.value
            operation = partial(self.learner.revoke, event_id, target_id=target_id, source=source)
        receipt = await asyncio.get_running_loop().run_in_executor(self._worker, operation)
        if (self._turn is None or receipt["replayed"]
                or receipt["before_sha256"] == receipt["adapter_sha256"]):
            return "listen", receipt, None
        question = self._turn.question
        slot = self._turn.slot
        if slot is None:
            def resolve():
                started = perf_counter()
                matched, metrics = self.learner.match_feedback_scope(question, event_id)
                if metrics is not None:
                    self.model_calls.append({
                        **metrics,
                        "purpose": "feedback_scope", "identity": item.sequence,
                        "question": question, "selected_slot": matched,
                        "started_at": started, "finished_at": perf_counter(),
                    })
                return matched

            try:
                slot = await asyncio.get_running_loop().run_in_executor(self._worker, resolve)
            except Exception as exc:
                # The update is already durable. Keep its receipt and fence old output.
                return "interrupt", receipt, f"{type(exc).__name__}: {exc}"
        if slot is None:
            return "interrupt", receipt, None
        return ("revise" if slot == receipt["slot"] else "listen"), receipt, None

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
            route, receipt, policy_error = await self._feedback_route(item)
            text = f"Confirmed feedback {item.operation} at adapter version {receipt['version']}"

        if route == "speak":
            self._turn = _Turn(text, item.slot, self.runner.committed_end_offset)
        if route in ("speak", "revise", "resume"):
            if self._turn is None:
                raise RuntimeError("resume requires an active question")
            evidence = "\n".join(self.inputs)[-1800:]
            context = _Response(self._turn, evidence, receipt, resume=route == "resume")
            if context.resume:
                revision = await self.runner.resume(context=context)
            else:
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
                    # Keep the live queue consumer frame out of a caller's traceback.
                    item.done.set_exception(exc.with_traceback(exc.__traceback__.tb_next))
            finally:
                self._queue.task_done()
                if self._queue.empty():
                    self._delivery_allowed.set()

    async def _stream_answer(self, request, messages, answer_prefix):
        response = request.context
        turn = response.turn
        loop = asyncio.get_running_loop()
        fragments = asyncio.Queue()
        stop = Event()
        self._active_generation_stop = stop
        previous = turn.last_delivery
        held = delivered = ""
        answer = None
        complete = False

        def invoke():
            started = perf_counter()
            result, metrics = self.learner.generate_stream(
                messages, max_new_tokens=self.answer_tokens, question=turn.question,
                stop_event=stop, on_text=lambda text: loop.call_soon_threadsafe(fragments.put_nowait, text),
                answer_prefix=answer_prefix,
            )
            self.model_calls.append({
                "purpose": "answer", "identity": request.revision, "messages": messages,
                "answer": result, "assistant_prefix": answer_prefix,
                "started_at": started, "finished_at": perf_counter(), **metrics,
            })
            return result

        def finish(future):
            if not future.cancelled():
                future.exception()
            fragments.put_nowait(None)

        worker = loop.run_in_executor(self._worker, invoke)
        worker.add_done_callback(finish)
        try:
            while (chunk := await fragments.get()) is not None:
                if not delivered:
                    held += chunk
                    if "listen".startswith(_claim_text(held)):
                        continue
                    chunk = held if answer_prefix else held.lstrip()
                await self._delivery_allowed.wait()
                yield chunk
                delivered += chunk
                turn.last_delivery = previous + delivered if response.resume else delivered
                turn.last_claim = turn.last_delivery.strip()
            answer = worker.result()
            if delivered and not delivered.endswith("\n"):
                await self._delivery_allowed.wait()
                yield "\n"
            complete = True
        finally:
            if self._active_generation_stop is stop:
                self._active_generation_stop = None
            if not worker.done():
                stop.set()
            if delivered:
                self.deliveries.append({
                    "revision": request.revision, "method": "stream", "previous_delivery": previous,
                    "model_answer": answer, "delivered": delivered, "complete": complete,
                })

    async def generate(self, request):
        turn = request.context.turn
        evidence = request.context.evidence
        feedback = request.context.feedback
        messages = question_messages(turn.question)
        if evidence:
            messages[-1]["content"] = (
                f"Recent observations (some may be unconfirmed):\n{evidence}\n\n"
                f"{messages[-1]['content']}"
            )
        answer_prefix = ""
        if request.context.resume:
            start = max(0, turn.output_start - request.committed_prefix_offset)
            prefix = request.committed_prefix[start:][-1800:]
            if prefix and self.stream_answers:
                answer_prefix = prefix
                messages[0]["content"] += (
                    " Continue the existing assistant reply after its supplied prefix. "
                    "Use the latest observations. Correct any superseded claim before continuing."
                )
            elif prefix:
                messages[-1]["content"] += (
                    f"\n\nAlready delivered:\n{prefix}\nContinue the response from this text "
                    "without repeating it. Use the latest observations."
                )
        if self.stream_answers and feedback is None and (request.context.resume or not turn.last_delivery):
            async with aclosing(self._stream_answer(request, messages, answer_prefix)) as stream:
                async for fragment in stream:
                    yield fragment
            return
        answer = await self._model_call(
            "answer", messages, max_new_tokens=self.answer_tokens, identity=request.revision,
            question=turn.question,
        )
        await self._delivery_allowed.wait()
        claim, delivery, method = answer, answer, "direct"
        if feedback is not None:
            claim = feedback["confirmed_answer"]
            delivery = _confirmed_delivery(turn, claim)
            method = "confirmed_feedback"
        elif turn.last_delivery and answer and not request.context.resume:
            messages = _messages(
                REPAIR_INSTRUCTION,
                f"Question: {turn.question}\nPrevious delivered answer:\n{turn.last_delivery[-1200:]}\n"
                f"Current answer:\n{answer}",
            )
            delivery = await self._model_call(
                "repair", messages, max_new_tokens=self.answer_tokens, identity=request.revision,
            )
            method = "model_repair"
            await self._delivery_allowed.wait()
        if not delivery or _claim_text(delivery) == "listen":
            return
        previous = turn.last_delivery
        yield delivery + "\n"
        # The runner advances the generator again only after committing the unit.
        turn.last_delivery = previous + "\n" + delivery if request.context.resume and previous else delivery
        turn.last_claim = turn.last_delivery if request.context.resume else claim
        self.deliveries.append({
            "revision": request.revision, "method": method, "previous_delivery": previous,
            "model_answer": answer, "delivered": delivery,
        })
