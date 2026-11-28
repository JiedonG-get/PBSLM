import tempfile
from pathlib import Path
import unittest

import numpy as np

from models.program_memory import AffineHypotheses, ProgramMemory, encode_field, decode_field, write_memory


class ProgramMemoryTests(unittest.TestCase):
    def test_program_and_literal_restore_identical_values(self):
        rng = np.random.default_rng(771)
        for size in (1, 3, 255, 256):
            for values in (rng.integers(0, 16, size, dtype=np.uint8), (3 * np.arange(size) + 7) % 16):
                values = values.astype(np.uint8)
                for program in (False, True):
                    np.testing.assert_array_equal(decode_field(encode_field(values, programs=program), size), values)

    def test_regions_masks_odd_pages_and_checksums(self):
        rng = np.random.default_rng(301)
        values = rng.integers(0, 16, (259, 2), dtype=np.uint8)
        regions = rng.integers(0, 16, 259, dtype=np.uint8)
        valid = rng.random((259, 2)) > .2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.cdm"
            write_memory(path, values, regions, valid)
            with ProgramMemory(path) as memory:
                for row in range(259):
                    for attr in range(2):
                        expected = int(values[row, attr]) if valid[row, attr] else None
                        self.assertEqual(memory.answer(row, int(regions[row]), attr), expected)
                        self.assertIsNone(memory.answer(row, (int(regions[row]) + 1) % 16, attr))
            raw = bytearray(path.read_bytes())
            raw[-1] ^= 1
            path.write_bytes(raw)
            with ProgramMemory(path) as memory:
                with self.assertRaises(ValueError):
                    memory.answer(258, int(regions[-1]), 0)

    def test_rule_learner_tracks_identifiability_and_contradictions(self):
        learner = AffineHypotheses()
        self.assertIsNone(learner.answer(3))
        learner.observe(0, 7)
        learner.observe(1, 10)
        self.assertEqual(learner.answer(9), (3 * 9 + 7) % 16)
        learner.observe(2, 0)
        self.assertIsNone(learner.answer(9))

    def test_entropy_pages_and_exclusive_publication(self):
        values = np.stack(((np.arange(256) * 3 + 2) % 16, (np.arange(256) * 5 + 7) % 16), axis=1).astype(np.uint8)
        regions = np.full(256, 3, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.cdm"
            write_memory(path, values, regions, page_codec="adaptive")
            with self.assertRaises(FileExistsError):
                write_memory(path, values, regions)
            with ProgramMemory(path) as memory:
                for row in range(256):
                    self.assertEqual(memory.answer(row, 3, 0), int(values[row, 0]))


if __name__ == "__main__":
    unittest.main()
