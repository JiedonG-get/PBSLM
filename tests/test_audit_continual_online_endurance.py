import json
from pathlib import Path
import tempfile
import unittest

from evaluation.audit_continual_online_endurance import read_completed_pairs, verify_saved_ledger
from runtime.online_learning import Feedback, OnlineLearningSession
from tests.test_online_learning import MemoryAdapter


class AuditContinualOnlineEnduranceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def test_checks_the_completed_prefix_without_reading_partial_next_pair(self):
        path = self.directory / "episodes.jsonl"
        rows = [
            {"pair": pair, "arm": arm, "adapter_version": 5 * (pair + 1)}
            for pair, arms in enumerate((("bm25", "scoped_lora"), ("scoped_lora", "bm25")))
            for arm in arms
        ]
        prefix = "".join(json.dumps(row) + "\n" for row in rows)
        path.write_text(prefix + '{"pair": 2')
        episodes, digest = read_completed_pairs(path, 2, finished=False)
        self.assertEqual([row["pair"] for row in episodes["scoped_lora"]], [0, 1])
        path.write_text(prefix)
        self.assertEqual(read_completed_pairs(path, 2, finished=True)[1], digest)
        path.write_text(prefix + '{"pair": 2')
        with self.assertRaisesRegex(ValueError, "beyond"):
            read_completed_pairs(path, 2, finished=True)

    def test_missing_pair_member_and_invalid_adapter_version_are_rejected(self):
        path = self.directory / "episodes.jsonl"
        row = {"pair": 0, "arm": "bm25", "adapter_version": 5}
        path.write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "missing completed row"):
            read_completed_pairs(path, 1, finished=False)
        path.write_text(json.dumps({**row, "adapter_version": 4}) + "\n")
        with self.assertRaisesRegex(ValueError, "adapter version"):
            read_completed_pairs(path, 1, finished=False)

    def test_verifies_persisted_weights_and_recomputed_active_feedback(self):
        path = self.directory / "ledger.sqlite3"
        learner = OnlineLearningSession(MemoryAdapter(), path)
        try:
            learner.apply(Feedback("first", "slot", "where", "Harbor", "verified"))
            learner.apply(Feedback("incorrect", "slot", "where", "Hill", "verified"))
            receipt = learner.revoke("undo", target_id="incorrect", source="verified")
        finally:
            learner.close()
        saved = {"version": 3, "sha256": receipt["adapter_sha256"],
                 "held_answer": "Harbor", "held_answer_correct": True}
        case = {"later_answer": "Harbor"}
        self.assertEqual(verify_saved_ledger(path, 3, saved, case)["active_feedback_ids"], ["first"])
        with self.assertRaisesRegex(ValueError, "checkpoint hash"):
            verify_saved_ledger(path, 3, {**saved, "sha256": "invalid"}, case)
