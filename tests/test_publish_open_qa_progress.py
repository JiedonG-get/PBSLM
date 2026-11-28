import json
from pathlib import Path
import tempfile
import unittest

from evaluation.eval_open_qa import selective_gate_passes
from evaluation.publish_open_qa_progress import summarize_report, summarize_tree


class OpenQAProgressPublishingTests(unittest.TestCase):
    def test_selective_gate_requires_coverage_and_a_bounded_error_rate(self):
        metrics = {"coverage": .25, "answered_error_rate": 0.}
        self.assertTrue(selective_gate_passes(metrics, .009))
        self.assertFalse(selective_gate_passes(metrics, .011))
        self.assertFalse(selective_gate_passes({**metrics, "coverage": .19}, .001))
        self.assertFalse(selective_gate_passes(metrics, None))

    def test_public_snapshot_contains_aggregates_without_question_or_prediction_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "development-nq_open"
            run.mkdir()
            (run / "report.json").write_text(json.dumps({
                "phase": "finished", "dataset": "nq_open", "stage": "development",
                "neural_parameters": 1000, "question": "private question text",
                "calibration": {"threshold": 2., "candidates": [{"prediction": "private answer"}]},
                "test": {"questions": 10, "correct": 1, "exact_match": .1,
                         "prediction": "private answer", "coverage": 1.},
            }))
            (root / "formal").mkdir()
            (root / "formal" / "status.json").write_text(json.dumps({
                "phase": "finished", "results": {"native-nq_open": {
                    "neural_parameters": 1000, "prediction_text": "private answer",
                    "test": {"questions": 10, "exact_match": .1, "coverage": .5,
                             "answer_text": "private answer"},
                }},
            }))

            summary = summarize_tree(root)
            encoded = json.dumps(summary, ensure_ascii=False)
            report = summarize_report(run / "report.json")
            self.assertEqual(report["test"]["questions"], 10)
            self.assertNotIn("private question text", encoded)
            self.assertNotIn("private answer", encoded)
            self.assertNotIn("prediction", report)
            self.assertNotIn("candidates", report["calibration"])


if __name__ == "__main__":
    unittest.main()
