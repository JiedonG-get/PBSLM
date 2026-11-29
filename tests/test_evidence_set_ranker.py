import unittest

import torch

from models.evidence_set_ranker import EvidenceSetRanker, answer_labels, contrastive_loss, set_loss


class EvidenceSetRankerTests(unittest.TestCase):
    def test_duplicated_span_leaves_source_balanced_logits_unchanged(self):
        torch.manual_seed(10)
        model = EvidenceSetRanker(4, source_context=True).eval()
        features = torch.rand(1, 4, 4)
        features[:, 2] = features[:, 0]
        answers = torch.tensor([[0, 1, 0, -1]])
        sources = torch.tensor([[0, 1, 0, -1]])
        first = torch.tensor([[True, True, False, False]])
        second = torch.tensor([[True, True, True, False]])
        with torch.inference_mode():
            before = model(features, answers, sources, first)
            after = model(features, answers, sources, second)
        for observed, expected in zip(after, before, strict=True):
            torch.testing.assert_close(observed, expected)

    def test_null_target_has_finite_loss_after_removing_all_evidence(self):
        model = EvidenceSetRanker(4, source_context=True)
        features = torch.ones(2, 3, 4)
        answers = torch.full((2, 3), -1)
        absent = torch.zeros_like(answers, dtype=torch.bool)
        outputs = model(features, answers, answers, absent)
        loss = set_loss(*outputs, answer_labels(answers, absent, absent))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(parameter.grad is None or parameter.grad.isfinite().all() for parameter in model.parameters()))

    def test_separation_ignores_missing_gold_and_penalizes_wrong_candidate(self):
        scores = torch.tensor([[1., 1.], [2., 3.]])
        null = torch.tensor([0., 0.])
        available = torch.ones_like(scores)
        labels = torch.tensor([[True, False], [False, False]])

        def added_loss(scores):
            return (contrastive_loss(scores, null, available, labels, "separate")
                    - contrastive_loss(scores, null, available, labels, "baseline"))

        original = added_loss(scores)
        scores[1] += 4.
        torch.testing.assert_close(original, added_loss(scores))
        scores[0, 1] += 3.
        self.assertGreater(added_loss(scores).item(), original.item())
