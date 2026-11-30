from pathlib import Path
import tempfile
import unittest

from runtime.online_learning import Feedback
from runtime.open_qa_memory import OpenQAMemory, open_evidence_session


class FixtureKnowledge:
    def __init__(self, path):
        self.path = path

    def retrieve(self, question, limit):
        return [{"id": 1, "text": "Kite", "title": "reference", "source": "fixture", "score": 0.}]


class FixtureReader:
    def answer(self, question, passages):
        return {"answer": passages[0]["text"], "confidence": 1., "agreement": len(passages),
                "evidence": [{"passage_id": passage["id"], "answer": passage["text"]}
                             for passage in passages]}


class OpenQAMemoryTests(unittest.TestCase):
    def test_exact_scopes_detect_conflicts_and_restore_previous_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "base").write_text("fixture")
            question = "Where is item 77?"
            similar = "Where is item 78?"
            first = Feedback("event-1", "record-77-source-a", question, "Maple", "confirmed-a")
            conflict = Feedback("event-2", "record-77-source-b", question, "Birch", "confirmed-b")
            knowledge = FixtureKnowledge(folder / "base")
            adapter = OpenQAMemory(knowledge, FixtureReader(), "a" * 64, scoped=True)
            database = folder / "memory.sqlite3"
            ledger = open_evidence_session(adapter, database)
            try:
                ledger.apply(first)
                answer, evidence = ledger.generate([], question="  WHERE IS ITEM 77? ")
                self.assertEqual(answer, "Maple")
                self.assertEqual(evidence["evidence"][0]["event_id"], first.event_id)
                self.assertEqual(ledger.generate([], question=similar)[0], "Kite")
                ledger.apply(conflict)
                answer, evidence = ledger.generate([], question=question)
                self.assertEqual(answer, "不确定")
                self.assertTrue(evidence["contested_evidence"])
            finally:
                ledger.close()
                adapter.close()

            adapter = OpenQAMemory(knowledge, FixtureReader(), "a" * 64, scoped=True)
            ledger = open_evidence_session(adapter, database)
            try:
                self.assertEqual(ledger.generate([], question=question)[0], "不确定")
                ledger.revoke("undo-2", target_id=conflict.event_id, source="confirmed-b")
                self.assertEqual(ledger.generate([], question=question)[0], "Maple")
                ledger.revoke("undo-1", target_id=first.event_id, source="confirmed-a")
                self.assertEqual(ledger.generate([], question=question)[0], "Kite")
            finally:
                ledger.close()
                adapter.close()
