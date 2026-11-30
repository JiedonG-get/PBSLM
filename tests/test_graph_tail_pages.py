from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from models.graph_tail_pages import GraphTailPages, write_tail_pages


class GraphTailPagesTests(unittest.TestCase):
    def test_reads_across_pages_and_at_final_object(self):
        tails = np.array([index % 11 for index in range(67)], dtype="<u4")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tails.pages"
            write_tail_pages(path, tails, page_size=32)
            with GraphTailPages(path) as pages:
                self.assertEqual(len(pages), len(tails))
                for first, last in ((0, 1), (31, 33), (17, 67), (66, 67)):
                    self.assertEqual(pages.read(first, last), tuple(tails[first:last]))
                with self.assertRaises(ValueError):
                    pages.read(66, 68)
