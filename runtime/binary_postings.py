"""Rank stored passage addresses with bitwise weighted set addition."""

from functools import lru_cache
from math import log2
import sqlite3

from runtime.bit_evidence import PAGE_BYTES, BitEvidence
from runtime.open_qa import LexicalKnowledge, query_terms


def integer_mask(evidence):
    if not evidence.pages:
        return 0
    raw = bytearray((evidence.pages[-1][0] + 1) * PAGE_BYTES)
    for page, bits in evidence.pages:
        offset = page * PAGE_BYTES
        raw[offset:offset + PAGE_BYTES] = bits.to_bytes(PAGE_BYTES, "little")
    return int.from_bytes(raw, "little")


def add_mask(planes, mask, weight):
    """Add a constant at all set positions without carry between addresses."""
    planes.extend([0] * max(0, weight.bit_length() - len(planes)))
    for index in range(weight.bit_length()):
        if not weight & (1 << index):
            continue
        carry, digit = mask, index
        while carry:
            if digit == len(planes):
                planes.append(0)
            prior = planes[digit]
            planes[digit] ^= carry
            carry &= prior
            digit += 1


def best_positions(planes, limit):
    if not planes:
        return []
    present = 0
    for plane in planes:
        present |= plane
    result = []
    while present and len(result) < limit:
        matching, score = present, 0
        for index in range(len(planes) - 1, -1, -1):
            high = matching & planes[index]
            if high:
                matching = high
                score |= 1 << index
        present ^= matching
        while matching and len(result) < limit:
            bit = matching & -matching
            result.append((bit.bit_length() - 1, -float(score)))
            matching ^= bit
    return result


class BinaryPostings:
    def __init__(self, path, knowledge_sha256):
        self.database = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            self.database.execute("PRAGMA cache_size=-16384")
            (expected, self.documents) = self.database.execute("SELECT knowledge_sha256, passages FROM metadata").fetchone()
            if expected != knowledge_sha256:
                raise ValueError("binary index belongs to another Wikipedia snapshot")
            self.database.execute("CREATE VIRTUAL TABLE temp.token USING fts5(text, tokenize='porter unicode61')")
            self.database.execute("CREATE VIRTUAL TABLE temp.stems USING fts5vocab(temp,token,'row')")
        except BaseException:
            self.database.close()
            raise
        self._posting = lru_cache(maxsize=256)(self._posting)

    def close(self):
        self._posting.cache_clear()
        self.database.close()

    def _posting(self, term):
        row = self.database.execute("SELECT df, positions, title FROM postings WHERE term=?", (term,)).fetchone()
        if row is None:
            return 0, 0, 0
        count, positions, title = row
        return count, integer_mask(BitEvidence.loads(positions)), integer_mask(BitEvidence.loads(title))

    def query_ids(self, question, limit):
        self.database.execute("DELETE FROM token")
        self.database.execute("INSERT INTO token(text) VALUES (?)", (" ".join(query_terms(question)),))
        planes = []
        for (term,) in self.database.execute("SELECT term FROM stems"):
            count, matches, title = self._posting(term)
            if count:
                weight = max(1, min(12, round(log2((self.documents + 1) / (count + 1)))))
                add_mask(planes, matches, weight)
                add_mask(planes, title, 2 * weight)
        return best_positions(planes, limit)


class BinaryKnowledge:
    """Open a payload database and its matching independently encoded postings."""

    def __init__(self, payload, index):
        self.payload = LexicalKnowledge(payload)
        try:
            (knowledge_sha256,) = self.payload.database.execute("SELECT knowledge_sha256 FROM binary_payload").fetchone()
            self.postings = BinaryPostings(index, knowledge_sha256)
        except BaseException:
            self.payload.close()
            raise
        self.path = payload

    def retrieve(self, question, limit=10):
        return self.payload.passages_by_id(self.postings.query_ids(question, limit))

    def close(self):
        self.postings.close()
        self.payload.close()
