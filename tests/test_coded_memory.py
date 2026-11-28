from pathlib import Path
from io import BytesIO
import tempfile
import unittest

import numpy as np
import torch

from evaluation.coded_risk import binomial_cdf, calibrate, risk_upper
from evaluation.provenance import capture
from models.address_reader import Address
from models.program_memory import ProgramMemory, write_memory
from runtime.coded_memory import CodedMemory, open_session, slot_for
from runtime.online_learning import Feedback


class Reader:
    def eval(self):
        return self

    def read(self, texts):
        return [Address(int(text), 3, 0, 1.) for text in texts]


class CodedMemoryTests(unittest.TestCase):
    def test_update_revoke_reopen_and_failure_preserve_knowledge(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_memory(path / "base.cdm", np.array([[4, 9]], dtype=np.uint8), np.array([3], dtype=np.uint8))
            with ProgramMemory(path / "base.cdm") as memory:
                adapter = CodedMemory(Reader(), memory, "a" * 64)
                session = open_session(adapter, path / "updates.sqlite3")
                try:
                    self.assertEqual(adapter.resolve("0")[0], 4)
                    first = Feedback("first", slot_for(0, 3, 0), "0", "7", "test")
                    session.apply(first)
                    saved = adapter.checkpoint()
                    self.assertTrue(session.apply(first)["replayed"])
                    session.apply(Feedback("second", slot_for(0, 3, 0), "0", "2", "test"))
                    self.assertEqual(adapter.resolve("0")[0], 2)
                    session.revoke("undo", target_id="second", source="test")
                    self.assertEqual(adapter.checkpoint(), saved)
                    with self.assertRaises(ValueError):
                        session.apply(Feedback("bad", "wrong slot", "0", "15", "test"))
                    self.assertEqual(adapter.checkpoint(), saved)
                    session.apply(Feedback("new", slot_for(5, 3, 0), "5", "11", "test"))
                    self.assertEqual(adapter.resolve("5")[0], 11)
                finally:
                    session.close()
                restored = CodedMemory(Reader(), memory, "a" * 64)
                session = open_session(restored, path / "updates.sqlite3")
                try:
                    self.assertEqual(restored.resolve("5")[0], 11)
                    session.revoke("forget", target_id="new", source="test")
                    self.assertIsNone(restored.resolve("5")[0])
                finally:
                    session.close()

    def test_exact_binomial_bound_and_zero_coverage(self):
        self.assertAlmostEqual(binomial_cdf(0, 100, .01), .99 ** 100)
        self.assertAlmostEqual(risk_upper(0, 1000, .05), 1 - .05 ** (1 / 1000), places=10)
        rows = [{"confidence": 1., "prediction": 3, "target": 3} for _ in range(2048)]
        self.assertEqual(calibrate(rows)["threshold"], 0.)
        self.assertEqual(calibrate([])["threshold"], 2.)

    def test_source_metadata_can_be_loaded_with_restricted_torch_loader(self):
        buffer = BytesIO()
        metadata = capture(("evaluation/provenance.py",))
        torch.save({"metadata": metadata, "weight": torch.ones(1)}, buffer)
        buffer.seek(0)
        self.assertEqual(torch.load(buffer, weights_only=True)["metadata"], metadata)


if __name__ == "__main__":
    unittest.main()
