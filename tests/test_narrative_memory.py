from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from models.narrative_reader import Instruction
from runtime.narrative_memory import NarrativeSession


class Reader:
    def eval(self):
        return self

    def read(self, sentences):
        return [{"move": Instruction("move", "alice", "kitchen", 1.),
                 "query": Instruction("query", "alice", None, 1.)}.get(sentence) for sentence in sentences]


class NarrativeMemoryTests(unittest.TestCase):
    def test_unresolved_observation_blocks_stale_answer_until_source_revoked(self):
        with tempfile.TemporaryDirectory() as directory:
            session = NarrativeSession(Reader(), "a" * 64, Path(directory) / "memory.sqlite3")
            try:
                session.observe("initial", "move", "test")
                self.assertEqual(session.answer("query")[0], "kitchen")
                session.observe("unresolved", "unsupported-language", "test")
                answer, metrics = session.answer("query")
                self.assertEqual(answer, "不确定")
                self.assertEqual(metrics["unresolved_sources"], ("unresolved",))
                session.revoke("remove", "unresolved", "test")
                self.assertEqual(session.answer("query")[0], "kitchen")
            finally:
                session.close()


if __name__ == "__main__":
    unittest.main()
