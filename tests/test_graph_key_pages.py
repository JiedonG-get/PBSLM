from pathlib import Path
import tempfile
import unittest

import numpy as np

from models.graph_key_pages import GraphKeyPages, write_key_pages


class GraphKeyPagesTests(unittest.TestCase):
    def test_exact_membership_at_page_boundaries_and_64_bit_gaps(self):
        keys = np.array([7, 97, 200, 480, 711, 900, 1000, 1001, (1 << 52) - 4], dtype="<u8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "keys.pages"
            write_key_pages(path, keys, page_size=8)
            with GraphKeyPages(path) as index:
                for position, key in enumerate(keys):
                    self.assertEqual(index.find(int(key)), position)
                for missing in (0, 98, 1002, (1 << 52) - 3):
                    self.assertIsNone(index.find(missing))
