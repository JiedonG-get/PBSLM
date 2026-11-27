import unittest

import torch

from evaluation.dialogue_routing_development import DEFAULT_FIXTURE, load_examples
from evaluation.frozen_dialogue_probe import DIAGNOSTIC, ensure_disjoint, feature_messages, question_folds, ridge_logits
from evaluation.dialogue_routing_development import ROUTES


class FrozenDialogueProbeTests(unittest.TestCase):
    def test_group_folds_do_not_share_an_active_question(self):
        _, development = load_examples(DEFAULT_FIXTURE.read_bytes())
        _, diagnostic = load_examples(DIAGNOSTIC.read_bytes())
        ensure_disjoint(development, diagnostic)
        covered = []
        for train, validation in question_folds(development):
            self.assertTrue({development[i]["question"] for i in train}.isdisjoint(
                development[i]["question"] for i in validation
            ))
            self.assertEqual({development[i]["expected_route"] for i in train}, set(ROUTES))
            covered.extend(validation)
        self.assertEqual(sorted(covered), list(range(len(development))))

    def test_features_exclude_expected_route_and_value(self):
        row = {
            "id": "test", "question": "Where?", "previous": "Old office", "input": "A report.",
            "expected_route": "listen", "expected_value": "REFERENCE-ONLY",
        }
        messages = feature_messages(row)
        self.assertNotIn("expected_route", messages[-1]["content"])
        self.assertNotIn("REFERENCE-ONLY", messages[-1]["content"])

    def test_ridge_keeps_the_label_order(self):
        train = torch.eye(3, dtype=torch.float64)
        test = train[[2, 0, 1]]
        result = ridge_logits(train, list(ROUTES), test, 0.1)
        self.assertEqual(result.argmax(dim=-1).tolist(), [2, 0, 1])
