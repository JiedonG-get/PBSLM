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

    def test_content_variants_use_full_matches_and_keep_exact_score(self):
        event = self.fixture["streams"][0]["events"][0]
        event["content_patterns"] = [r"17 plus 26 is 43"]
        predictions = [
            {"arm": "lora", "stream_id": stream["id"], "event_id": row["event_id"], "answer": ""}
            for stream in self.fixture["streams"] for row in stream["events"] if row["operation"] == "query"
        ]
        predictions[0]["answer"] = "17 PLUS 26 is 43."
        result = score(self.fixture, predictions, ("lora",))["lora"]
        self.assertEqual(result["exact"], 0)
        self.assertEqual(result["content_correct"], 1)
        self.assertEqual(result["anchors_content_correct_then_lost"], 1)
        predictions[0]["answer"] = "17 plus 26 is 43, but the answer is 33."
        self.assertEqual(score(self.fixture, predictions, ("lora",))["lora"]["content_correct"], 0)

    def test_holdout_is_disjoint_and_annotation_fields_remain_private(self):
        holdout = load_fixture(DEFAULT_FIXTURE.with_name("online_learning_holdout_v1.json").read_bytes())
        dev_ids = {stream["id"] for stream in self.fixture["streams"]}
        self.assertTrue(dev_ids.isdisjoint(stream["id"] for stream in holdout["streams"]))
        self.assertEqual(len(holdout["streams"]), 8)
        for stream in public_streams(holdout):
            for event in stream["events"]:
                self.assertNotIn("content_patterns", event)
                self.assertNotIn("bad_content_patterns", event)


if __name__ == "__main__":
    unittest.main()
