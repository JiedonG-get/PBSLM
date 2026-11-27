import json
from pathlib import Path
import tempfile
import unittest

from runtime.online_learning import Feedback, OnlineLearningSession


class MemoryAdapter:
    fingerprint = "test adapter"

    def __init__(self):
        self.values = {}
        self.fail = False
        self.fits = 0

    def checkpoint(self):
        return json.dumps(self.values, sort_keys=True).encode()

    def restore(self, data):
        self.values = json.loads(data)

    def fit(self, examples):
        self.values = {item.question: item.answer for item in examples}
        self.fits += 1
        if self.fail:
            raise ArithmeticError("injected failure after mutation")
        return {"steps": len(examples)}

    def generate(self, messages, *, max_new_tokens):
        return self.values.get(messages, "unknown"), {"max_new_tokens": max_new_tokens}


def feedback(event="learn", slot="a", question="where", answer="hill"):
    return Feedback(event, slot, question, answer, "trusted test source")


class OnlineLearningTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.database = Path(self.directory.name) / "learner.sqlite3"
        self.adapter = MemoryAdapter()
        self.session = OnlineLearningSession(self.adapter, self.database, capacity=2)
        self.addCleanup(self.session.close)

    def test_later_correction_and_selective_revoke_restore_checkpoint(self):
        old = self.session.apply(feedback())
        unrelated = self.session.apply(feedback("keep", "b", "who", "visitor"))
        correction = self.session.apply(feedback("correct", answer="valley"))
        self.assertEqual(self.session.generate("where", expected_version=3)[0], "valley")
        self.assertEqual(correction["active_feedback_ids"], ["keep", "correct"])
        self.assertEqual(correction["confirmed_answer"], "valley")
        undo = self.session.revoke("undo", target_id="correct", source="verified")
        self.assertEqual(undo["adapter_sha256"], unrelated["adapter_sha256"])
        self.assertEqual(undo["before_sha256"], correction["adapter_sha256"])
        self.assertEqual(undo["confirmed_answer"], "hill")
        self.assertEqual(self.session.generate("where")[0], "hill")
        self.assertEqual(self.session.generate("who")[0], "visitor")
        self.assertEqual(self.session.audit()[0]["action"]["event_id"], "learn")
        self.assertEqual(self.session.audit()[-1]["action"]["target_id"], "correct")
        self.assertNotEqual(old["before_sha256"], old["adapter_sha256"])
        with self.assertRaisesRegex(RuntimeError, "revision expired"):
            self.session.generate("where", expected_version=3)

    def test_duplicate_payload_replays_without_training(self):
        first = self.session.apply(feedback())
        second = self.session.apply(feedback())
        self.assertEqual(second, {**first, "replayed": True})
        with self.assertRaisesRegex(ValueError, "different payload"):
            self.session.apply(feedback(answer="ridge"))
        self.assertEqual(self.adapter.fits, 1)
        self.assertEqual(self.session.version, 1)

    def test_revoke_inactive_feedback_does_not_change_weights_or_reappear(self):
        self.session.apply(feedback())
        correction = self.session.apply(feedback("correct", answer="valley"))
        inactive = self.session.revoke("drop-old", target_id="learn", source="verified")
        self.assertEqual(inactive["adapter_sha256"], correction["adapter_sha256"])
        self.assertEqual(inactive["training"]["steps"], 0)
        with self.assertRaisesRegex(ValueError, "unrevoked"):
            self.session.revoke("drop-again", target_id="learn", source="verified")
        self.session.revoke("drop-current", target_id="correct", source="verified")
        self.assertEqual(self.session.generate("where")[0], "unknown")

    def test_disk_state_and_failed_fit_are_atomic(self):
        initial = self.session.apply(feedback())
        self.adapter.fail = True
        with self.assertRaises(ArithmeticError):
            self.session.apply(feedback("retry", answer="ridge"))
        self.assertEqual(self.session.generate("where")[0], "hill")
        self.assertEqual(len(self.session.audit()), 1)
        adapter = MemoryAdapter()
        restored = OnlineLearningSession(adapter, self.database, capacity=2)
        self.addCleanup(restored.close)
        self.assertEqual(restored.version, 1)
        self.assertEqual(restored.audit()[0]["adapter_sha256"], initial["adapter_sha256"])
        self.assertEqual(restored.generate("where")[0], "hill")
        self.assertEqual(restored.apply(feedback("retry", answer="ridge"))["version"], 2)
        with self.assertRaisesRegex(RuntimeError, "another session"):
            self.session.generate("where")

    def test_capacity_error_does_not_store_feedback(self):
        self.session.apply(feedback())
        self.session.apply(feedback("learn-second", "b", "who", "visitor"))
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.session.apply(feedback("over-limit", "c", "when", "Monday"))
        self.assertEqual(self.session.version, 2)
        self.assertEqual(self.session.generate("when")[0], "unknown")
        self.assertEqual(self.adapter.fits, 2)


if __name__ == "__main__":
    unittest.main()
