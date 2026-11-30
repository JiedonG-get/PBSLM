import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from models.binary_polynomial_memory import PolynomialConstraints, decode, encode, monomials, truth_table
from runtime.binary_postings import add_mask, best_positions
from runtime.bit_evidence import PAGE_BITS, BitEvidence
from runtime.bit_evidence_journal import BitEvidenceJournal


class BitEvidenceTests(unittest.TestCase):
    def test_serialization_preserves_sparse_and_dense_pages(self):
        addresses = [0, 924, *range(PAGE_BITS + 64, 2 * PAGE_BITS, 2), 2 * PAGE_BITS + 5]
        evidence = BitEvidence.from_indexes(2 * PAGE_BITS + 6, addresses)
        raw = evidence.dumps()
        self.assertEqual(list(BitEvidence.loads(raw).positions()), addresses)
        with self.assertRaises(ValueError):
            BitEvidence.loads(raw[:-1])

    def test_overlap_is_removed_by_event_identity(self):
        base = BitEvidence.from_indexes(5000, (5, 4500))
        left = BitEvidence.from_indexes(5000, (4, 5))
        right = BitEvidence.from_indexes(5000, (5, 4501))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "journal.sqlite3"
            journal = BitEvidenceJournal(path, base)
            try:
                self.assertTrue(journal.apply("left", left))
                self.assertTrue(journal.apply("right", right))
                self.assertFalse(journal.apply("right", right))
                self.assertEqual(journal.read(), base ^ left ^ right)
            finally:
                journal.close()
            journal = BitEvidenceJournal(path, base)
            try:
                self.assertTrue(journal.revoke("left"))
                self.assertEqual(journal.read(), base ^ right)
                self.assertFalse(journal.revoke("left"))
                self.assertTrue(journal.revoke("right"))
                self.assertEqual(journal.read(), base)
            finally:
                journal.close()

    def test_weighted_ranking_does_not_carry_into_nearby_addresses(self):
        scores = [0] * 150
        planes = []
        rng = random.Random(6791)
        for weight in (8, 32, 5, 1, 1, 17, 63, 2):
            addresses = rng.sample(range(len(scores)), 100)
            add_mask(planes, sum(1 << index for index in addresses), weight)
            for index in addresses:
                scores[index] += weight
        expected = sorted(((index, -value) for index, value in enumerate(scores) if value), key=lambda item: (item[1], item[0]))
        self.assertEqual(best_positions(planes, 100), expected[:100])

    def test_rule_and_residual_remain_exact(self):
        variables = 10
        terms = monomials(variables, 2)
        coefficients = np.random.default_rng(123).integers(0, 256, len(terms), dtype=np.uint8)
        exact = truth_table(variables, terms, coefficients)
        table = exact.copy()
        table[127] ^= 56
        raw, exceptions = encode(table, variables)
        self.assertEqual(exceptions, 1)
        np.testing.assert_array_equal(decode(raw), table)
        learned = PolynomialConstraints(variables, 2)
        self.assertIsNone(learned.answer(1))
        for address in terms:
            learned.observe(address, int(exact[address]))
        self.assertEqual(learned.answer(127), exact[127])
        learned.observe(127, int(table[127]))
        self.assertIsNone(learned.answer(0))
