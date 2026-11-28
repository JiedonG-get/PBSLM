"""Learned addressing and versioned, reversible updates of discrete knowledge codes."""

import hashlib
import struct

from models.duplex_lm import file_sha256
from runtime.online_learning import OnlineLearningSession


ENTRY = struct.Struct("<IBBB")
COUNT = struct.Struct("<I")


def slot_for(site, region, attribute):
    return f"S{site}-R{region}-{attribute}"


class CodedMemory:
    """Shared neural reader plus immutable compiled pages and a small delta code."""

    def __init__(self, reader, memory, checkpoint_sha256, *, threshold=.99):
        if len(checkpoint_sha256) != 64 or not 0 <= threshold <= 2:
            raise ValueError("a reader hash and valid confidence threshold are required")
        self.reader = reader.eval()
        self.memory = memory
        self.threshold = threshold
        self._overlay = {}
        identity = f"pbslm.coded.memory.v1:{checkpoint_sha256}:{file_sha256(memory.path)}:{threshold}"
        self.fingerprint = hashlib.sha256(identity.encode()).hexdigest()

    def checkpoint(self):
        entries = sorted(self._overlay.items())
        return COUNT.pack(len(entries)) + b"".join(ENTRY.pack(*key, value) for key, value in entries)

    def restore(self, raw):
        if len(raw) < COUNT.size:
            raise ValueError("truncated discrete knowledge snapshot")
        (count,) = COUNT.unpack_from(raw)
        if len(raw) != COUNT.size + ENTRY.size * count:
            raise ValueError("invalid discrete snapshot size")
        restored = {}
        for offset in range(COUNT.size, len(raw), ENTRY.size):
            site, region, attribute, value = ENTRY.unpack_from(raw, offset)
            key = site, region, attribute
            if region >= 16 or attribute >= 2 or value >= 16 or key in restored:
                raise ValueError("invalid discrete knowledge record")
            restored[key] = value
        self._overlay = restored

    def fit(self, records):
        addresses = self.reader.read([record.question for record in records])
        updated = {}
        for record, address in zip(records, addresses, strict=True):
            key, value = self.checked_code(record, address)
            if key in updated:
                raise ValueError("multiple active slots resolve to the same address")
            updated[key] = value
        self._overlay = updated
        return {"local_codes": len(updated), "snapshot_bytes": COUNT.size + ENTRY.size * len(updated),
                "gradient_steps": 0}

    def checked_code(self, record, address):
        if address is None or address.confidence < self.threshold or not 0 <= address.site < 1 << 32:
            raise ValueError("feedback address was rejected by the learned reader")
        if not 0 <= address.region < 16 or address.attribute not in (0, 1):
            raise ValueError("invalid discrete feedback coordinates")
        if record.slot != slot_for(*address.key):
            raise ValueError("feedback slot differs from its learned address")
        if not record.answer.isdecimal() or not 0 <= int(record.answer) < 16:
            raise ValueError("feedback answer must be a four-bit integer")
        return address.key, int(record.answer)

    def resolve(self, question):
        address = self.reader.read([question])[0]
        if address is None or address.confidence < self.threshold:
            return None, {"address": None, "confidence": address.confidence if address else 0.}
        value = self._overlay.get(address.key)
        source = "online_code" if value is not None else "compiled_page"
        if value is None:
            value = self.memory.answer(*address.key)
        return value, {"address": address.key, "confidence": address.confidence, "source": source,
                       "reader_threshold": self.threshold}

    def generate_for(self, question, messages, *, max_new_tokens):
        value, metrics = self.resolve(question)
        return str(value) if value is not None else "不确定", metrics


def open_session(adapter, database, *, capacity=256, indexed=False):
    if indexed:
        from runtime.indexed_codes import IndexedCodeSession

        return IndexedCodeSession(adapter, database)
    return OnlineLearningSession(adapter, database, capacity=capacity)
