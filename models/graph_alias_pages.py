"""Seekable, lossless name bindings shared across lexically adjacent aliases."""

from functools import lru_cache
import struct
import zlib


ENTRY = struct.Struct("<HHI")


def encode_aliases(rows):
    encoded = bytearray()
    previous = b""
    for name, entity in rows:
        data = name.encode()
        prefix = 0
        for old, new in zip(previous, data):
            if old != new:
                break
            prefix += 1
        suffix = data[prefix:]
        encoded.extend(ENTRY.pack(prefix, len(suffix), entity))
        encoded.extend(suffix)
        previous = data
    return zlib.compress(encoded, level=3)


def decode_aliases(payload):
    expanded = zlib.decompress(payload)
    position = 0
    previous = b""
    while position < len(expanded):
        prefix, length, entity = ENTRY.unpack_from(expanded, position)
        start = position + ENTRY.size
        position = start + length
        if prefix > len(previous) or position > len(expanded):
            raise ValueError("invalid prefix-coded graph alias")
        previous = previous[:prefix] + expanded[start:position]
        yield previous.decode(), entity


class AliasBank:
    def __init__(self, database):
        self.database = database
        self._paged = database.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='alias_pages'"
        ).fetchone() is not None
        self._decode = lru_cache(maxsize=32)(lambda payload: dict(decode_aliases(payload)))

    def lookup(self, name):
        if not self._paged:
            row = self.database.execute("SELECT entity FROM aliases WHERE name=?", (name,)).fetchone()
            return None if row is None else row[0]
        row = self.database.execute(
            "SELECT body FROM alias_pages WHERE anchor<=? ORDER BY anchor DESC LIMIT 1", (name,),
        ).fetchone()
        return None if row is None else self._decode(row[0]).get(name)

    def label(self, entity):
        row = self.database.execute("SELECT name FROM labels WHERE entity=?", (entity,)).fetchone()
        return None if row is None else row[0]

    def close(self):
        self._decode.cache_clear()
        self.database.close()
