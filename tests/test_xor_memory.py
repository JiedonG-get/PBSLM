from pathlib import Path
import tempfile
import unittest

import numpy as np

from models.xor_memory import XorMemory, write_xor_memory


class XorMemoryTests(unittest.TestCase):
    def test_exact_stored_values_and_integrity(self):
        rng = np.random.default_rng(733)
        for size in (1, 7, 513, 4096):
            keys = rng.integers(0, 1 << 63, size, dtype=np.uint64)
            values = rng.integers(0, 16, size, dtype=np.uint8)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "facts.xor"
                write_xor_memory(path, keys, values, fingerprint_bits=9)
                with XorMemory(path) as memory:
                    self.assertEqual([memory.answer(int(key)) for key in keys], values.tolist())
                raw = bytearray(path.read_bytes())
                raw[-34] ^= 1
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    XorMemory(path)

    def test_variable_width_value_codes(self):
        rng = np.random.default_rng(491)
        keys = rng.integers(0, 1 << 63, 513, dtype=np.uint64)
        for bits in (1, 9, 20, 24):
            values = rng.integers(0, 1 << bits, 513, dtype=np.uint32)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "codes.xor"
                write_xor_memory(path, keys, values, value_bits=bits, fingerprint_bits=8)
                with XorMemory(path) as memory:
                    self.assertEqual([memory.answer(int(key)) for key in keys], values.tolist())

    def test_original_published_format_remains_readable(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "experiments/coded_memory/xor_capacity/xor-1933-8192-16.xor"
        with XorMemory(path) as memory:
            self.assertEqual(memory.entries, 8192)
            self.assertEqual(memory.value_bits, 4)


if __name__ == "__main__":
    unittest.main()
