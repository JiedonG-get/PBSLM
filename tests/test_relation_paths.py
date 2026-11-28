import unittest

from models.relation_paths import RelationPaths


class RelationPathsTests(unittest.TestCase):
    def test_learn_two_step_program_and_abstain_on_missing_entity(self):
        learner = RelationPaths(("owner", "location"), maximum_length=2)
        graph = {("apple", "owner"): ("alice",), ("alice", "location"): ("office",)}
        learner.observe(graph, "apple", ("office",))
        self.assertEqual(learner.candidates, (("owner", "location"),))
        other = {("stone", "owner"): ("bob",), ("bob", "location"): ("garden",)}
        self.assertEqual(learner.answer(other, "stone"), frozenset(("garden",)))
        self.assertIsNone(learner.answer(other, "absent"))


if __name__ == "__main__":
    unittest.main()
