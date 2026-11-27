import asyncio
import tempfile
import threading
import unittest
from pathlib import Path

from runtime.continual_chat import ContinuousLearningChat, REPAIR_INSTRUCTION, ROUTE_INSTRUCTION
from runtime.online_learning import Feedback, OnlineLearningSession, QA_INSTRUCTION
from runtime.scoped_learning import ScopedOnlineAdapter
from tests.test_online_learning import MemoryAdapter


class ScriptedAdapter(MemoryAdapter):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()
        self.gate = False

    def generate(self, messages, *, max_new_tokens):
        if self.gate:
            self.gate = False
            self.started.set()
            if not self.release.wait(2):
                raise TimeoutError("test gate did not release")
        return self.values.get("Where?", "Original"), {}

    def generate_frozen(self, messages, *, max_new_tokens):
        system, detail = [message["content"] for message in messages]
        if system == REPAIR_INSTRUCTION:
            current = detail.split("Current answer:\n")[1]
            return f"Correction: {current}", {}
        assert system == ROUTE_INSTRUCTION
        label = detail.rsplit("Incoming text: ", 1)[1]
        return label, {}


class StreamingAdapter(ScriptedAdapter):
    def __init__(self):
        super().__init__()
        self.stream_prompts = []
        self.stream_prefixes = []
        self.stop_observed = threading.Event()

    def generate_stream(self, messages, *, max_new_tokens, on_text, stop_event, question,
                        answer_prefix=""):
        self.stream_prompts.append(messages[-1]["content"])
        self.stream_prefixes.append(answer_prefix)
        if len(self.stream_prompts) == 1:
            on_text("The route starts")
            if not stop_event.wait(3):
                raise TimeoutError("explicit interruption did not reach the stream")
            self.stop_observed.set()
            on_text("OUTDATED SUFFIX")
            return "The route starts", {"interrupted": True}
        on_text(" at the north gate.")
        return "at the north gate.", {"interrupted": False}


class ScopedDialogueAdapter(ScriptedAdapter):
    def __init__(self):
        super().__init__()
        self.scope_inputs = []
        self.fail_matching = False

    def fit(self, examples):
        return {**super().fit(examples), "training_input_tokens": 0, "training_target_tokens": 0}

    def generate_frozen(self, messages, *, max_new_tokens):
        instruction, detail = (message["content"] for message in messages)
        if instruction == ROUTE_INSTRUCTION and detail.endswith("Incoming text: Where is it now?"):
            return "SPEAK", {}
        if instruction == QA_INSTRUCTION:
            return "No confirmed answer.", {}
        return super().generate_frozen(messages, max_new_tokens=max_new_tokens)

    def score_frozen_labels(self, conversations, labels):
        if self.fail_matching:
            raise ValueError("injected scope inference failure")
        details = [messages[-1]["content"] for messages in conversations]
        self.scope_inputs.append(details)
        scores = [(2, 0) if text.endswith("Question 2: Where?") else (0, 2) for text in details]
        return scores, {"model_calls": 1, "input_tokens": 4 * len(scores), "output_tokens": 0}


class MatchedFeedbackChatTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model = ScopedDialogueAdapter()
        self.learner = OnlineLearningSession(ScopedOnlineAdapter(self.model), Path(directory.name) / "ledger.sqlite")
        self.addCleanup(self.learner.close)
        self.chat = ContinuousLearningChat(self.learner)
        self.addAsyncCleanup(self.chat.close)
        await self.chat.feedback(Feedback("initial", "place", "Where?", "Harbor", "verified"))
        opened = await self.chat.receive("Where is it now?")
        self.assertEqual(opened["route"], "speak")
        await self.chat.flush()
        self.assertEqual(self.chat.runner.output, "Harbor\n")

    async def test_binds_relevant_feedback_and_withdraws_when_no_replacement_remains(self):
        independent = await self.chat.feedback(Feedback("other", "who", "Who?", "Sato", "verified"))
        self.assertEqual(independent["route"], "listen")
        amended = await self.chat.feedback(Feedback("amended", "place", "Where?", "Ridge", "verified"))
        await self.chat.flush()
        self.assertEqual(amended["route"], "revise")
        self.assertIn("Correction: I withdraw my previous answer. The confirmed answer is Ridge.", self.chat.runner.output)
        prior = await self.chat.revoke("discard-old", target_id="initial", source="verified")
        self.assertEqual(prior["route"], "listen")
        retracted = await self.chat.revoke("discard-new", target_id="amended", source="verified")
        await self.chat.flush()
        self.assertEqual(retracted["route"], "revise")
        self.assertFalse(any(row["kind"] == "generation_failed" for row in self.chat.runner.journal))
        self.assertTrue(self.chat.runner.output.endswith("I don't have a confirmed replacement.\n"))
        self.assertEqual(self.chat.deliveries[-1]["model_answer"], "No confirmed answer.")
        self.assertEqual(retracted["feedback"]["active_feedback_ids"], ["other"])
        scope_calls = [row for row in self.chat.model_calls if row["purpose"] == "feedback_scope"]
        self.assertEqual([row["selected_slot"] for row in scope_calls], ["place"] * 3)
        self.assertTrue(all(value not in text for details in self.model.scope_inputs for text in details
                            for value in ("Harbor", "Ridge", "Sato")))

    async def test_scope_failure_preserves_committed_receipt_and_invalidates_old_speech(self):
        self.model.fail_matching = True
        amendment = await self.chat.feedback(Feedback("amended", "place", "Where?", "Ridge", "verified"))
        await self.chat.flush()
        self.assertEqual(amendment["route"], "interrupt")
        self.assertIn("injected scope inference failure", amendment["policy_error"])
        self.assertEqual(amendment["feedback"]["confirmed_answer"], "Ridge")
        self.assertEqual(self.learner.audit()[-1]["active_feedback_ids"], ["amended"])
        self.assertEqual(self.chat.runner.output, "Harbor\n")


class ContinuousStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_interrupt_reaches_decoder_and_resume_receives_committed_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = StreamingAdapter()
            learner = OnlineLearningSession(adapter, Path(directory) / "stream.sqlite")
            chat = ContinuousLearningChat(learner, stream_answers=True)
            try:
                with self.assertRaisesRegex(RuntimeError, "active question"):
                    await chat.resume()
                first = await chat.ask("Describe the route.")
                fragment = await chat.runner.wait_event(
                    lambda event: event["kind"] == "output_committed"
                    and event["generation_revision"] == first["revision"],
                )
                self.assertEqual(fragment["unit"], "The route starts")
                self.assertFalse(adapter.stop_observed.is_set())
                observation = chat.receive("LISTEN")
                interruption = chat.interrupt()
                self.assertTrue(await asyncio.to_thread(adapter.stop_observed.wait, 1))
                self.assertEqual((await observation)["route"], "listen")
                self.assertEqual((await interruption)["route"], "interrupt")
                resumed = await chat.resume()
                await chat.flush()
                self.assertEqual(resumed["route"], "resume")
                self.assertEqual(chat.runner.output, "The route starts at the north gate.\n")
                self.assertEqual(adapter.stream_prefixes, ["", "The route starts"])
                self.assertIn("LISTEN", adapter.stream_prompts[-1])
                self.assertEqual(
                    [item["unit"] for item in chat.runner.committed
                     if item["revision"] == first["revision"]],
                    ["The route starts"],
                )
                cancelled, completed = list(chat.deliveries)
                self.assertFalse(cancelled["complete"])
                self.assertTrue(completed["complete"])
                self.assertEqual(completed["previous_delivery"], "The route starts")
            finally:
                await chat.close()
                learner.close()

    async def test_unrelated_input_keeps_the_original_stream(self):
        release = threading.Event()

        class BackgroundAdapter(ScriptedAdapter):
            def generate_stream(self, messages, *, max_new_tokens, on_text, stop_event, question,
                                answer_prefix=""):
                self.stop = stop_event
                on_text("The route starts")
                if not release.wait(5):
                    raise TimeoutError("test did not release the stream")
                on_text(" at the north gate.")
                return "The route starts at the north gate.", {"interrupted": stop_event.is_set()}

        with tempfile.TemporaryDirectory() as directory:
            adapter = BackgroundAdapter()
            learner = OnlineLearningSession(adapter, Path(directory) / "stream.sqlite")
            chat = ContinuousLearningChat(learner, stream_answers=True, answer_tokens=8)
            try:
                question = await chat.ask("Describe the route.", slot="route")
                await chat.runner.wait_event(
                    lambda event: event["kind"] == "output_committed"
                    and event["generation_revision"] == question["revision"],
                )
                observations = [chat.receive("LISTEN") for _ in range(3)]
                self.assertFalse(adapter.stop.is_set())
                release.set()
                self.assertEqual([row["route"] for row in await asyncio.gather(*observations)],
                                 ["listen", "listen", "listen"])
                await chat.flush()
                self.assertFalse(adapter.stop.is_set())
                self.assertEqual(chat.runner.output, "The route starts at the north gate.\n")
                self.assertEqual({row["revision"] for row in chat.runner.committed}, {question["revision"]})
                self.assertEqual(len(chat.deliveries), 1)
                self.assertTrue(chat.deliveries[0]["complete"])
            finally:
                release.set()
                await chat.close()
                learner.close()


class ContinuousLearningChatTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.model = ScriptedAdapter()
        self.learner = OnlineLearningSession(self.model, Path(self.directory.name) / "ledger.sqlite3")
        self.addCleanup(self.learner.close)
        self.chat = ContinuousLearningChat(self.learner)
        self.addAsyncCleanup(self.chat.close)

    def update(self, event_id, answer, *, slot="site"):
        return self.chat.feedback(Feedback(event_id, slot, "Where?", answer, "test-verified"))

    async def start_answer(self):
        self.model.gate = True
        ticket = await self.chat.ask("Where?", slot="site")
        self.assertTrue(await asyncio.to_thread(self.model.started.wait, 1))
        return ticket["revision"]

    async def test_feedback_received_during_inference_blocks_stale_commit(self):
        old_revision = await self.start_answer()
        try:
            pending = self.update("learn", "Updated")
            self.assertFalse(pending.done())
            self.assertEqual(self.chat.runner.output, "")
        finally:
            self.model.release.set()
        revised = await pending
        await self.chat.flush()
        self.assertEqual(revised["route"], "revise")
        self.assertEqual(self.chat.runner.output, "Updated\n")
        self.assertFalse(any(item["revision"] == old_revision for item in self.chat.runner.committed))
        answer_calls = [call for call in self.chat.model_calls if call["purpose"] == "answer"]
        self.assertLessEqual(answer_calls[0]["started_at"], revised["received_at"])
        self.assertGreaterEqual(answer_calls[0]["finished_at"], revised["received_at"])
        self.assertEqual([call["adapter_version"] for call in answer_calls], [0, 1])

    async def test_background_decision_during_inference_keeps_existing_speech(self):
        old_revision = await self.start_answer()
        try:
            pending = self.chat.receive("LISTEN")
            self.assertFalse(pending.done())
        finally:
            self.model.release.set()
        self.assertEqual((await pending)["route"], "listen")
        await self.chat.flush()
        self.assertEqual(self.chat.runner.output, "Original\n")
        self.assertEqual(self.chat.runner.committed[0]["revision"], old_revision)
        self.assertFalse(any(event["kind"] == "cancel_requested" for event in self.chat.runner.journal))
        self.assertEqual(self.learner.audit(), [])

    async def test_postcommit_repair_reuses_delivered_prefix_and_reverted_adapter(self):
        await self.update("a", "Harbor")
        await self.chat.ask("Where?", slot="site")
        await self.chat.flush()
        self.assertEqual(self.chat.runner.output, "Harbor\n")
        correction = await self.update("b", "Ridge")
        await self.chat.flush()
        undo = await self.chat.revoke("undo", target_id="b", source="test-verified")
        await self.chat.flush()
        self.assertEqual((correction["route"], undo["route"]), ("revise", "revise"))
        delivered = list(self.chat.deliveries)
        self.assertEqual([item["method"] for item in delivered],
                         ["direct", "confirmed_feedback", "confirmed_feedback"])
        self.assertEqual(delivered[1]["previous_delivery"], "Harbor")
        self.assertEqual(delivered[2]["previous_delivery"], delivered[1]["delivered"])
        self.assertIn("I withdraw my previous answer. The confirmed answer is Ridge.", delivered[1]["delivered"])
        self.assertIn("I withdraw my previous answer. The confirmed answer is Harbor.", delivered[2]["delivered"])
        self.assertEqual(self.chat.runner.output, "".join(item["delivered"] + "\n" for item in delivered))
        self.assertEqual(self.learner.audit()[0]["adapter_sha256"], undo["feedback"]["adapter_sha256"])

    async def test_revoking_last_feedback_for_active_slot_withdraws_its_answer(self):
        await self.chat.feedback(Feedback("other", "unrelated", "Who?", "Sato", "test"))
        await self.update("a", "Harbor")
        await self.chat.ask("Where?", slot="site")
        await self.chat.flush()
        undo = await self.chat.revoke("undo", target_id="a", source="test-verified")
        await self.chat.flush()
        self.assertEqual(undo["route"], "revise")
        self.assertIsNone(undo["feedback"]["confirmed_answer"])
        self.assertEqual(undo["feedback"]["active_feedback_ids"], ["other"])
        self.assertEqual(self.chat.runner.output, "Harbor\nCorrection: I withdraw my previous answer. "
                         "I don't have a confirmed replacement.\n")
        duplicate = await self.update("a", "Harbor")
        await self.chat.flush()
        self.assertEqual(duplicate["route"], "listen")
        self.assertTrue(duplicate["feedback"]["replayed"])
        self.assertEqual(len(self.chat.runner.committed), 2)

    async def test_model_routes_ordinary_text_and_keeps_evaluation_data_out(self):
        self.assertEqual((await self.chat.receive("LISTEN"))["route"], "listen")
        await self.chat.flush()
        self.assertEqual(self.chat.runner.output, "")
        self.assertEqual((await self.chat.receive("SPEAK"))["route"], "speak")
        await self.chat.flush()
        self.assertEqual(self.chat.runner.output, "Original\n")
        self.assertEqual((await self.chat.receive("REVISE"))["route"], "revise")
        await self.chat.flush()
        self.assertEqual(self.chat.runner.output, "Original\nCorrection: Original\n")
        self.assertEqual([call["purpose"] for call in self.chat.model_calls],
                         ["route", "route", "answer", "route", "answer", "repair"])
