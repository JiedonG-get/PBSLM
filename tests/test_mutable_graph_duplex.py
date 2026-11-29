from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from runtime.duplex import DuplexSession, Pulse, Revocation
from runtime.mutable_graph_duplex import MutableGraphLedger
from runtime.narrative_duplex import GroundedDuplexEngine
from runtime.online_learning import Feedback


class MutableGraphDuplexTests(unittest.IsolatedAsyncioTestCase):
    async def test_graph_correction_revises_inflight_output_and_reopens(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "graph.sqlite"
            query = json.dumps({"start": 1, "relations": [1, 2]})
            with closing(MutableGraphLedger(path)) as ledger:
                correction = Feedback("correction", "graph", "correct destination", json.dumps([
                    {"subject": 2, "relation": 2, "target": 3, "present": False},
                    {"subject": 2, "relation": 2, "target": 4, "present": True},
                ]), "notice")
                ledger.apply(Feedback("initial", "graph", "initial route", json.dumps([
                    {"subject": 1, "relation": 1, "target": 2, "present": True},
                    {"subject": 2, "relation": 2, "target": 3, "present": True},
                ]), "notice"))
                pending, events = [], []

                def queue_update(event):
                    if not pending:
                        pending.append(session.feedback(correction))

                session = DuplexSession(GroundedDuplexEngine(ledger), ledger=ledger, on_output=queue_update,
                                        on_event=events.append, output_interval=.001)
                try:
                    initial = await session.submit(Pulse(text=query))
                    await session.flush(timeout=5)
                    update = await pending[0]
                    self.assertEqual(update["action"], "revise")
                    self.assertTrue(update["during_speech"])
                    self.assertFalse(any(event["kind"] == "output_committed" and event["at"] > update["at"]
                                         and event["speech_epoch"] == initial["speech_epoch"] for event in events))
                    self.assertEqual("".join(event["text"] for event in events if event["kind"] == "output_committed"
                                             and event["speech_epoch"] == update["speech_epoch"]), "Correction, Q4.")
                    replay = await session.feedback(correction)
                    self.assertTrue(replay["receipt"]["replayed"])
                finally:
                    await session.close()
            with closing(MutableGraphLedger(path)) as ledger:
                self.assertEqual(ledger.generate([], question=query, expected_version=ledger.version)[0], "Q4")
                revocation = Revocation(event_id="undo", target_id="correction", source="notice")
                ledger.revoke(revocation.event_id, target_id=revocation.target_id, source=revocation.source)
                answer, proof = ledger.generate([], question=query, expected_version=ledger.version)
                self.assertEqual(answer, "Q3")
                self.assertEqual(proof["evidence"]["nodes"], [[-1, 1, 1, 2], [0, 2, 2, 3]])
