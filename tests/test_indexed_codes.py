from pathlib import Path
import tempfile
import unittest

import numpy as np

from models.address_reader import Address
from models.program_memory import ProgramMemory, write_memory
from runtime.coded_memory import CodedMemory, open_session, slot_for
from runtime.online_learning import Feedback


class Reader:
    def eval(self):
        return self

    def read(self, texts):
        return [Address(int(text), 3, 0, 1.) for text in texts]


class IndexedCodeTests(unittest.TestCase):
    def test_local_update_inactive_revocation_reopen_and_concurrent_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_memory(root / "base.cdm", np.array([[4, 9]], dtype=np.uint8), np.array([3], dtype=np.uint8))
            with ProgramMemory(root / "base.cdm") as base:
                adapter = CodedMemory(Reader(), base, "a" * 64)
                session = open_session(adapter, root / "codes.sqlite3", indexed=True)
                other_adapter = CodedMemory(Reader(), base, "a" * 64)
                other = open_session(other_adapter, root / "codes.sqlite3", indexed=True)
                first = Feedback("first", slot_for(0, 3, 0), "0", "7", "test")
                try:
                    session.apply(first)
                    self.assertEqual(session.generate([], question="0")[0], "7")
                    with self.assertRaises(RuntimeError):
                        other.generate([], question="0")
                    self.assertTrue(session.apply(first)["replayed"])
                    session.apply(Feedback("second", slot_for(0, 3, 0), "0", "2", "test"))
                    session.revoke("inactive", target_id="first", source="test")
                    self.assertEqual(session.generate([], question="0")[0], "2")
                    session.revoke("second-undo", target_id="second", source="test")
                    self.assertEqual(session.generate([], question="0")[0], "4")
                    with self.assertRaises(ValueError):
                        session.apply(Feedback("bad", "invalid-slot", "0", "2", "test"))
                    self.assertEqual(session.statistics()["active_codes"], 0)
                    session.apply(Feedback("new", slot_for(9, 3, 0), "9", "15", "test"))
                finally:
                    session.close()
                    other.close()
                restored = open_session(CodedMemory(Reader(), base, "a" * 64), root / "codes.sqlite3", indexed=True)
                try:
                    self.assertEqual(restored.generate([], question="9")[0], "15")
                    self.assertEqual(restored.statistics()["active_codes"], 1)
                    self.assertEqual(len(restored.audit()), 5)
                finally:
                    restored.close()


if __name__ == "__main__":
    unittest.main()
