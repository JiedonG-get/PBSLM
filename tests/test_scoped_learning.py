import json
from pathlib import Path
import tempfile
import unittest

from runtime.online_learning import Feedback, OnlineLearningSession, question_messages
from runtime.scoped_learning import ROUTING_INSTRUCTION, ScopedOnlineAdapter, route_question_pairwise


class Adapter:
    fingerprint = "test scoped adapter"

    def __init__(self):
        self.answer = None
        self.routed = []
        self.inference = []
        self.routing_answers = {}

    def checkpoint(self):
        return json.dumps(self.answer).encode()

    def restore(self, weights):
        self.answer = json.loads(weights)

    def fit(self, records):
        assert len(records) == 1
        record = records[0]
        self.answer = {"question": record.question, "answer": record.answer}
        return {"steps": 1, "training_input_tokens": 1, "training_target_tokens": 1}

    def generate_frozen(self, messages, *, max_new_tokens):
        metrics = {"input_tokens": 5, "output_tokens": 1}
        if messages[0]["content"] != ROUTING_INSTRUCTION:
            return "Frozen base answer", metrics
        request = json.loads(messages[-1]["content"])
        self.routed.append(request)
        return self.routing_answers.get(request["query"], "NONE"), metrics

    def generate(self, messages, *, max_new_tokens):
        self.inference.append({"answer": self.answer, "messages": messages})
        return self.answer["answer"], {"input_tokens": 7, "output_tokens": 1}


class ScopedOnlineAdapterTests(unittest.TestCase):
    def setUp(self):
        self.model = Adapter()
        self.adapter = ScopedOnlineAdapter(self.model, router="list")
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.database = Path(self.directory.name) / "ledger.sqlite"
        self.learner = OnlineLearningSession(self.adapter, self.database)
        self.addCleanup(self.learner.close)

    def test_questions_route_to_independent_slot_weights_and_selective_rollback(self):
        self.learner.apply(Feedback("a1", "a-site", "Where does exhibit A go?", "Copper Quay", "test"))
        both = self.learner.apply(Feedback("b1", "b-person", "Who files record B?", "Evelyn Hart", "test"))
        self.model.routing_answers["Where does exhibit A go?"] = "1"
        self.model.routing_answers["Who files record B?"] = "2"
        answer_a, metrics_a = self.learner.generate(
            question_messages("Where does exhibit A go?"), question="Where does exhibit A go?",
        )
        self.assertEqual(answer_a, "Copper Quay")
        answer_b, metrics_b = self.learner.generate(
            question_messages("Who files record B?"), question="Who files record B?",
        )
        self.assertEqual(answer_b, "Evelyn Hart")
        self.assertEqual([metrics_a["feedback_route"]["selected_event_id"],
                          metrics_b["feedback_route"]["selected_event_id"]], ["a1", "b1"])
        self.assertEqual(self.model.routed[-1], {
            "query": "Who files record B?",
            "candidates": [
                {"candidate": 1, "question": "Where does exhibit A go?"},
                {"candidate": 2, "question": "Who files record B?"},
            ],
        })
        self.assertNotIn("Evelyn Hart", self.model.inference[-1]["messages"][-1]["content"])

        self.learner.apply(Feedback("a2", "a-site", "Where does exhibit A go?", "Juniper Pier", "test"))
        self.assertEqual(self.learner.generate(question_messages("Where does exhibit A go?"),
                                               question="Where does exhibit A go?")[0], "Juniper Pier")
        self.assertEqual(self.learner.generate(question_messages("Who files record B?"),
                                               question="Who files record B?")[0], "Evelyn Hart")
        restored = self.learner.revoke("undo-a2", target_id="a2", source="test")
        self.assertEqual(restored["confirmed_answer"], "Copper Quay")
        self.assertEqual(restored["adapter_sha256"], both["adapter_sha256"])
        self.assertEqual(restored["training"]["reused_slots"], 1)
        self.assertEqual(self.learner.generate(question_messages("Where does exhibit A go?"),
                                               question="Where does exhibit A go?")[0], "Copper Quay")

    def test_unmatched_question_returns_frozen_answer_without_loading_a_slot(self):
        self.learner.apply(Feedback("a1", "a-site", "Where does exhibit A go?", "Copper Quay", "test"))
        question = "Where is a different item?"
        for label in ("NONE", "2", "1 because the archive is related", '{"candidate":0}',
                      '{"candidate":true}', '{"candidate":1,"candidate":1}'):
            with self.subTest(label=label):
                self.model.routing_answers[question] = label
                answer, metrics = self.learner.generate(question_messages(question), question=question)
                self.assertEqual(answer, "Frozen base answer")
                self.assertIsNone(metrics["feedback_route"]["selected_event_id"])
        self.assertEqual(self.model.inference, [])

    def test_checkpoint_persists_one_adapter_per_active_slot(self):
        self.learner.apply(Feedback("a1", "a-site", "Where does exhibit A go?", "Copper Quay", "test"))
        self.learner.apply(Feedback("b1", "b-person", "Who files record B?", "Evelyn Hart", "test"))
        base = Adapter()
        adapter = ScopedOnlineAdapter(base, router="list")
        reopened = OnlineLearningSession(adapter, self.database)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.version, 2)
        self.assertEqual(reopened.audit()[-1]["active_feedback_ids"], ["a1", "b1"])
        self.assertEqual(adapter.checkpoint(), self.adapter.checkpoint())
        base.routing_answers["Who files record B?"] = "2"
        answer, metrics = reopened.generate(
            question_messages("Who files record B?"), question="Who files record B?",
        )
        self.assertEqual(answer, "Evelyn Hart")
        self.assertEqual(metrics["feedback_route"]["selected_event_id"], "b1")

    def test_single_candidate_uses_one_based_route_labels(self):
        self.learner.apply(Feedback("a1", "a-site", "Where does exhibit A go?", "Copper Quay", "test"))
        question = "Where does exhibit A go?"
        for label in ("1.", '{"candidate":1}'):
            self.model.routing_answers[question] = label
            answer, _ = self.learner.generate(question_messages(question), question=question)
            self.assertEqual(answer, "Copper Quay")

    def test_pairwise_pass_is_ordered_and_excludes_answer_values(self):
        a = Feedback("first", "a", "Where is the key?", "A hidden answer", "test")
        b = Feedback("second", "b", "Who has the key?", "Another hidden answer", "test")
        seen = []

        def score(pairs, labels):
            seen.extend(pair[-1]["content"] for pair in pairs)
            self.assertEqual(labels, ("A", "B"))
            return [(1, 4), (4, 2)], {"model_calls": 1, "input_tokens": 50, "output_tokens": 0}

        selected, trace = route_question_pairwise(score, "Who keeps the key?", [b, a])
        self.assertEqual(seen, [
            "Question 1: Who keeps the key?\nQuestion 2: Where is the key?",
            "Question 1: Who keeps the key?\nQuestion 2: Who has the key?",
        ])
        self.assertIs(selected, b)
        self.assertEqual(trace["margins"], {"first": -3.0, "second": 2.0})
        self.assertEqual(trace["input_tokens"], 50)

        def tied(pairs, labels):
            return [(4, 2)] * len(pairs), {}

        self.assertIsNone(route_question_pairwise(tied, "Ambiguous", [a, b])[0])


if __name__ == "__main__":
    unittest.main()
