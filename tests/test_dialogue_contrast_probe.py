import unittest

import torch

from evaluation.dialogue_contrast_data import generate_splits
from evaluation.dialogue_contrast_probe import HOLDOUT, decisions, digest_rows, evaluate
from evaluation.dialogue_routing_development import DEFAULT_FIXTURE, load_examples
from evaluation.frozen_dialogue_probe import ensure_disjoint


class DialogueContrastProbeTests(unittest.TestCase):
    def test_frozen_splits_are_disjoint_and_matched(self):
        data = generate_splits()
        self.assertEqual({key: len(rows) for key,rows in data.items()}, {"train": 1056, "validation": 264})
        self.assertEqual(digest_rows(data["train"]), digest_rows(generate_splits()["train"]))
        _, holdout = load_examples(HOLDOUT.read_bytes())
        _, dev = load_examples(DEFAULT_FIXTURE.read_bytes())
        self.assertEqual(len(holdout), 88)
        ensure_disjoint(data["train"], data["validation"])
        ensure_disjoint(data["train"] + data["validation"] + dev, holdout)
        group = {row["category"]: row for row in data["train"] if row["group"] == "en-train-000"}
        self.assertEqual(group["change"]["question"], group["rumor"]["question"])
        self.assertIn(group["change"]["expected_value"], group["rumor"]["input"])
        self.assertEqual(group["change"]["expected_route"], "revise")
        self.assertEqual(group["rumor"]["expected_route"], "listen")
        self.assertIsNone(group["none_notice"]["question"])

    def test_uncertain_correction_is_silent_and_malformed_reply_is_counted(self):
        scores = torch.tensor([[0.2, 0.25, 0.1], [0, 0.7, 0.2], [0.7, 0.1, 0.3]])
        self.assertEqual(decisions(scores, 0.1), ["listen", "revise", "speak"])
        rows = [{"expected_route": "revise", "category": "withdraw"}, {"expected_route": "listen"}]
        result = evaluate(rows, ["interrupt", "revise"])
        self.assertEqual(result["correct"], 0)
        self.assertEqual(result["confusion"]["revise"]["interrupt"], 1)
        self.assertEqual(result["false_corrections"], 1)
        self.assertEqual(result["by_category"]["withdraw"]["items"], 1)
