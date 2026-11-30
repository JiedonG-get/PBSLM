import json
from pathlib import Path
import tempfile
import unittest

from runtime.duplex import DuplexSession, Pulse, Revocation
from runtime.narrative_duplex import GroundedDuplexEngine
from runtime.online_learning import Feedback, OnlineLearningSession
from runtime.relation_path_memory import RelationPathMemory, edge_slot, relation_slot


def memory():
    return RelationPathMemory(
        {(0, 0): (1,), (1, 1): (2,), (3, 0): (4,), (4, 1): (5,)},
        ("fit", "bridge", "fit-result", "test", "other-bridge", "test-result"),
        (0, 1),
    )


def evidence(event_id, subject, answers, *, exception=False):
    return Feedback(event_id, relation_slot(subject, exception=exception), subject, json.dumps(answers), "test")


class RelationPathMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_edge_correction_revises_a_dependent_query_and_survives_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "feedback.sqlite3"
            ledger = OnlineLearningSession(memory(), database)
            ledger.apply(evidence("example", "fit", ["fit-result"]))
            engine = GroundedDuplexEngine(ledger)
            session = DuplexSession(engine, ledger=ledger, on_event=engine.observe_event, output_interval=.06)
            try:
                await session.submit(Pulse(text="test"))
                await session.wait_event(lambda item: item["kind"] == "output_committed")
                correction = Feedback("edge-1", edge_slot("other-bridge", 1), "other-bridge",
                                      json.dumps(["fit-result"]), "test")
                received = await session.feedback(correction)
                self.assertEqual((received["action"], received["during_speech"]), ("revise", True))
                _, detail = ledger.generate([], question="test")
                self.assertEqual(detail["entities"], ["fit-result"])
                self.assertEqual({item["event_id"] for item in detail["evidence"]}, {"example", "edge-1"})
            finally:
                await session.close()
                ledger.close()
            reopened = OnlineLearningSession(memory(), database)
            try:
                self.assertEqual(reopened.generate([], question="test")[1]["entities"], ["fit-result"])
                removed = Feedback("edge-2", edge_slot("other-bridge", 1), "other-bridge", "[]", "test")
                reopened.apply(removed)
                self.assertEqual(reopened.generate([], question="test")[1]["entities"], [])
                reopened.revoke("undo-2", target_id="edge-2", source="test")
                self.assertEqual(reopened.generate([], question="test")[1]["entities"], ["fit-result"])
                reopened.revoke("undo-1", target_id="edge-1", source="test")
                self.assertEqual(reopened.generate([], question="test")[1]["entities"], ["test-result"])
            finally:
                reopened.close()

    async def test_verified_feedback_can_revise_an_unseen_subject_while_speaking(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "feedback.sqlite3"
            ledger = OnlineLearningSession(memory(), database)
            engine = GroundedDuplexEngine(ledger)
            session = DuplexSession(engine, ledger=ledger, on_event=engine.observe_event, output_interval=.06)
            try:
                await session.submit(Pulse(text="test"))
                await session.wait_event(lambda item: item["kind"] == "output_committed")
                first = evidence("fit-1", "fit", ["fit-result"])
                learned = await session.feedback(first)
                self.assertEqual((learned["action"], learned["during_speech"]), ("revise", True))
                self.assertEqual(ledger.generate([], question="test")[1]["entities"], ["test-result"])

                override = evidence("test-exception", "test", ["fit-result"], exception=True)
                corrected = await session.feedback(override)
                self.assertEqual(ledger.generate([], question="test")[1]["entities"], ["fit-result"])
                self.assertGreater(corrected["speech_epoch"], learned["speech_epoch"])
                replayed = await session.feedback(override)
                self.assertTrue(replayed["receipt"]["replayed"])
                self.assertEqual(replayed["speech_epoch"], corrected["speech_epoch"])

                restored = await session.feedback(Revocation("undo-exception", override.event_id, "test"))
                self.assertEqual(ledger.generate([], question="test")[1]["entities"], ["test-result"])
                self.assertGreater(restored["speech_epoch"], corrected["speech_epoch"])
                await session.flush()
                self.assertEqual(ledger.version, 3)
            finally:
                await session.close()
                ledger.close()

            reopened = OnlineLearningSession(memory(), database)
            try:
                self.assertEqual(reopened.generate([], question="test")[1]["entities"], ["test-result"])
                wrong = evidence("wrong-fit", "fit", ["other-bridge"])
                reopened.apply(wrong)
                self.assertEqual(reopened.generate([], question="test")[1]["entities"], [])
                reopened.revoke("undo-wrong", target_id=wrong.event_id, source="test")
                self.assertEqual(reopened.generate([], question="test")[1]["entities"], ["test-result"])
                with self.assertRaises(ValueError):
                    reopened.apply(evidence("invalid", "fit", ["not-bound"]))
                self.assertEqual(reopened.version, 5)
                self.assertEqual(reopened.generate([], question="test")[1]["entities"], ["test-result"])
                reopened.revoke("undo-fit", target_id=first.event_id, source="test")
                self.assertEqual(reopened.generate([], question="test")[1]["entities"], [])
            finally:
                reopened.close()
