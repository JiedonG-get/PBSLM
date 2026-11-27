import unittest

from evaluation.dialogue_routing_development import (
    DEFAULT_FIXTURE, decision_input, load_examples, parse_extraction, summarize,
)


class DialogueRoutingDevelopmentTests(unittest.TestCase):
    def test_no_reference_fields_in_model_input(self):
        _, rows = load_examples(DEFAULT_FIXTURE.read_bytes())
        self.assertEqual(len(rows), 32)
        for row in rows:
            self.assertEqual(set(decision_input(row)), {"active_question", "previous_answer", "incoming"})

    def test_extraction_requires_verbatim_new_value(self):
        self.assertEqual(parse_extraction("Lumen Hall.", "It moved to Lumen Hall.", "Slate Arcade"),
                         ("replace", "Lumen Hall"))
        self.assertEqual(parse_extraction("Hall", "It moved to Hallmark.", "Slate Arcade"),
                         ("invalid", None))
        self.assertEqual(parse_extraction("岚桥台。", "改到岚桥台。", "芦星台"), ("replace", "岚桥台"))
        self.assertEqual(parse_extraction("Unknown", "It moved to Lumen Hall.", "Slate Arcade"),
                         ("invalid", None))
        self.assertEqual(parse_extraction("Slate Arcade.", "It remains Slate Arcade.", "Slate Arcade"),
                         ("invalid", None))
        self.assertEqual(parse_extraction("WITHDRAW.", "The notice was canceled.", "Slate Arcade"),
                         ("withdraw", None))
        self.assertEqual(parse_extraction("LISTEN", "No new announcement.", "Slate Arcade"),
                         ("listen", None))

    def test_route_correctness_and_value_correctness_are_distinct(self):
        sample = [{
            "expected_route": "revise", "expected_value": "B",
            "routes": {"candidate": "revise"}, "extraction": {"operation": "replace", "value": "C"},
        }]
        result = summarize(sample)["candidate"]
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["correct_replacement_or_withdrawal"], 0)

    def test_new_holdout_is_sealed_and_disjoint_from_development(self):
        _, development = load_examples(DEFAULT_FIXTURE.read_bytes())
        _, holdout = load_examples(DEFAULT_FIXTURE.with_name("dialogue_routing_holdout_v1.json").read_bytes())
        self.assertEqual(len(holdout), 64)
        self.assertEqual(sum(row["id"].startswith("zh-") for row in holdout), 32)
        self.assertEqual(sum(row["expected_route"] == "revise" for row in holdout), 16)
        self.assertTrue({row["input"] for row in holdout}.isdisjoint(row["input"] for row in development))
        self.assertTrue(all("expected_route" not in decision_input(row) for row in holdout))
