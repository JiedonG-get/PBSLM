import unittest

from evaluation.continual_online_endurance import commit_units, stale_commits, verify_audit


class ContinualOnlineEnduranceTests(unittest.TestCase):
    def test_stale_fragment_is_counted_only_for_the_invalidated_revision(self):
        rows = [
            {"kind": "output_committed", "generation_revision": 7, "at": 1.0, "unit": "visible"},
            {"kind": "output_committed", "generation_revision": 7, "at": 2.0, "unit": "stale"},
            {"kind": "output_committed", "generation_revision": 8, "at": 3.0, "unit": "current"},
            {"kind": "generation_cancelled", "generation_revision": 7, "at": 2.1},
        ]
        self.assertEqual([row["unit"] for row in commit_units(rows, 7)], ["visible", "stale"])
        self.assertEqual(stale_commits(rows, 7, 101.5, 100), 1)
        self.assertEqual(stale_commits(rows, 7, 102.5, 100), 0)

    def test_audit_checks_each_edge_and_saved_version(self):
        rows = [
            {"version": 1, "before_sha256": "initial", "adapter_sha256": "learned"},
            {"version": 2, "before_sha256": "learned", "adapter_sha256": "updated"},
        ]
        self.assertEqual(verify_audit(rows, 2), "updated")
        with self.assertRaisesRegex(ValueError, "audit length"):
            verify_audit(rows, 1)
        rows[1]["before_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "chain broke"):
            verify_audit(rows, 2)
