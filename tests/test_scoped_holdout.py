from pathlib import Path
import unittest

from evaluation.online_learning_compare import load_fixture, public_streams
from evaluation.score_scoped_holdout import MATCHED_ARMS, route_references, score_routes


FIXTURES = Path(__file__).resolve().parents[1] / "evaluation" / "fixtures"


class ScopedHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture((FIXTURES / "online_learning_scoped_holdout_v2.json").read_bytes())
        self.references = route_references(self.fixture)

    def test_routing_references_are_causal_and_sealed(self):
        self.assertEqual(len(self.references), 96)
        self.assertEqual(sum(expected is not None for expected, _, _ in self.references.values()), 48)
        self.assertTrue(all(
            "route_expected" not in event
            for stream in public_streams(self.fixture) for event in stream["events"]
        ))
        prior = [
            load_fixture((FIXTURES / name).read_bytes())
            for name in ("online_learning_dev_v1.json", "online_learning_holdout_v1.json")
        ]
        queries = {event["question"] for stream in self.fixture["streams"] for event in stream["events"]
                   if event["operation"] == "query"}
        self.assertTrue(queries.isdisjoint(
            event["question"] for fixture in prior for stream in fixture["streams"] for event in stream["events"]
            if event["operation"] == "query"
        ))

    def test_matched_arms_distinguish_misses_and_forbid_archived_candidates(self):
        predictions = [
            {"arm": arm, "stream_id": key[0], "event_id": key[1], "evidence_ids": [],
             "feedback_route": {"candidate_ids": list(candidates), "selected_event_id": None}}
            for arm in MATCHED_ARMS for key, (_, candidates, _) in self.references.items()
        ]
        result = score_routes(self.fixture, predictions)
        self.assertEqual(result["matched_routes"], 96)
        self.assertEqual(result["by_arm"]["scoped_lora"], {"correct_fallback": 48, "missed_slot": 48})
        predictions[0]["feedback_route"]["candidate_ids"] = ["not-yet-active"]
        with self.assertRaisesRegex(ValueError, "candidate visibility"):
            score_routes(self.fixture, predictions)
