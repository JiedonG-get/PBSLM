import json
import unittest

from evaluation.online_learning_compare import DEFAULT_FIXTURE, evidence_for, load_fixture, public_streams, score


class OnlineLearningComparisonTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture(DEFAULT_FIXTURE.read_bytes())

    def test_public_queries_exclude_references_and_future_updates(self):
        case = public_streams(self.fixture)[0]
        query = next(event for event in case["events"] if event["event_id"] == "e09")
        self.assertEqual(set(query), {"operation", "event_id", "question"})
        events = case["events"]
        probe = next(index for index, event in enumerate(events) if event["event_id"] == "e09")
        actions = [event for event in events[:probe] if event["operation"] != "query"]
        before, ids = evidence_for("explicit_state", actions, query["question"], 2)
        self.assertIn("Ivory Wharf", before)
        self.assertNotIn("Cobalt Wing", before)
        self.assertEqual(ids, ["e03", "e08"])
        after, ids = evidence_for("explicit_state", [event for event in events
                                                    if event["operation"] != "query"],
                                  query["question"], 2)
        self.assertIn("Juniper Pier", after)
        self.assertIn("Cobalt Wing", after)
        self.assertNotIn("Ivory Wharf", after)
        self.assertEqual(ids, ["e03", "e06", "e10"])

    def test_score_reports_wrong_feedback_and_lost_anchor_separately(self):
        predictions = []
        for stream in self.fixture["streams"]:
            for event in stream["events"]:
                if event["operation"] == "query":
                    answer = event.get("bad_answer", event["answers"][0])
                    if event["case"] == "anchor_after":
                        answer = "changed"
                    predictions.append({
                        "arm": "lora", "stream_id": stream["id"], "event_id": event["event_id"],
                        "answer": answer,
                    })
        result = score(self.fixture, predictions, ("lora",))["lora"]
        self.assertEqual(result["bad_feedback_answered_exactly"], 2)
        self.assertEqual(result["anchors_correct_then_lost"], 2)
        self.assertEqual(result["by_case"]["after_revocation"], {"exact": 2, "items": 2})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            score(self.fixture, predictions[:-1], ("lora",))

    def test_rejects_training_and_query_overlap(self):
        self.fixture["streams"][0]["events"][2]["question"] = "What is 17 plus 26?"
        with self.assertRaisesRegex(ValueError, "distinct from"):
            load_fixture(json.dumps(self.fixture).encode())


if __name__ == "__main__":
    unittest.main()
