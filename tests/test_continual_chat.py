import asyncio
import tempfile
import threading
import unittest
from pathlib import Path

from runtime.continual_chat import ContinuousLearningChat, REPAIR_INSTRUCTION, ROUTE_INSTRUCTION
from runtime.online_learning import Feedback, OnlineLearningSession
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
