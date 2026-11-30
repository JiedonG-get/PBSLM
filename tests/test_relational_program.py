import unittest

from models.narrative_reader import Instruction
from models.relational_program import RelationalProgram


class RelationalProgramTests(unittest.TestCase):
    def test_possession_location_history_and_unknowns(self):
        state = RelationalProgram()
        events = (Instruction("move", "alice", "kitchen", 1.), Instruction("take", "alice", "apple", 1.),
                  Instruction("move", "alice", "office", 1.), Instruction("move", "alice", "garden", 1.),
                  Instruction("drop", "alice", "apple", 1.), Instruction("move", "alice", "hall", 1.))
        for index, event in enumerate(events):
            state.apply(event, index + 1)
        self.assertEqual(state.answer("apple")[0], "garden")
        before = state.apply(Instruction("before_query", "apple", "garden", 1.), 7)
        self.assertEqual(before[0], "office")
        self.assertIn(5, before[1])
        self.assertIsNone(state.answer("unknown")[0])
        self.assertEqual(state.version, 6)


if __name__ == "__main__":
    unittest.main()
