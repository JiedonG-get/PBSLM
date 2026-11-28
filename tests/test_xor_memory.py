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


if __name__ == "__main__":
    unittest.main()
