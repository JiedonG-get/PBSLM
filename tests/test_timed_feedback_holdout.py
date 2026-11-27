import unittest

from evaluation.timed_feedback_holdout import FIXTURES, has_claim, load_scenarios, public_events, score_scenario


class TimedFeedbackHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_scenarios(FIXTURES.read_bytes())

    def test_later_facts_are_not_visible_in_the_initial_question_or_background(self):
        self.assertEqual(len(self.cases), 6)
        for case in self.cases:
            steps = {stage: (op, body) for stage, op, body in public_events(case)}
            self.assertEqual(steps["start_question"], ("ask", (case["initial_question"], case["slot"])))
            self.assertEqual(steps["inflight_update"][1].answer, case["revised"])
            self.assertNotIn(case["revised"], steps["start_question"][1][0])
            self.assertNotIn(case["incorrect"], steps["background"][1])
            self.assertEqual(steps["erroneous_feedback"][1].event_id, steps["revoke_error"][1][1])

    def test_scoring_distinguishes_visible_correction_from_the_raw_model_answer(self):
        case = self.cases[0]
        stages = {}
        for index, (name, _, _) in enumerate(public_events(case), 1):
            stages[name] = {"admission": {"revision": index, "route": "listen", "received_at": 102.0}}
        first_generation = stages["start_question"]["admission"]["revision"]
        revoke_generation = stages["revoke_error"]["admission"]["revision"]
        trace = {
            "stages": stages, "runner_started_at": 100.0,
            "calls": [
                {"identity": first_generation, "purpose": "answer", "answer": case["original"],
                 "started_at": 101.0, "finished_at": 103.0},
                {"identity": revoke_generation, "purpose": "answer", "answer": case["incorrect"]},
            ],
            "journal": [
                {"kind": "output_committed", "generation_revision": first_generation, "at": 2.1,
                 "unit": case["original"]},
                {"kind": "output_committed", "generation_revision": revoke_generation, "at": 3.0,
                 "unit": f"Correction: I withdraw my previous answer. The confirmed answer is {case['revised']}."},
            ],
            "learning_audit": [{"action": {"event_id": "undo-bad"},
                                "active_feedback_ids": ["current", "independent"]}],
        }
        result = score_scenario(case, trace)
        self.assertTrue(result["checks"]["inflight_admission_overlap"])
        self.assertFalse(result["checks"]["no_stale_output_after_ingress"])
        self.assertEqual(result["stale_fragments_after_ingress"], 1)
        self.assertTrue(result["checks"]["postcommit_repair_followed_revocation"])
        self.assertFalse(result["answers"]["revoke_error"]["raw_answer_correct"])
        self.assertEqual(result["answers"]["revoke_error"]["first_commit_seconds"], 1)
        self.assertFalse(has_claim("A Pearl Counter somewhere and Bramble Desk here", "Pearl Counter", ["Bramble Desk"]))
        self.assertFalse(has_claim("Pearl Counterfeit", "Pearl Counter", []))
