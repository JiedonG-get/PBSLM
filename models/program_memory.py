"""Lossless random-access four-bit knowledge, compiled into programs and residuals."""

from hashlib import blake2b
import mmap
import os
from pathlib import Path
import struct
import tempfile
from threading import RLock
import zlib

import numpy as np


LEGACY_MAGIC = b"PBSCDM01"
MAGIC = b"PBSCDM02"
HEADER = struct.Struct("<8sQII")
PAGE_SIZE = 256
VALUES = 16


def pack_nibbles(values):
    values = np.asarray(values, dtype=np.uint8).ravel()
    padded = np.zeros(len(values) + len(values) % 2, dtype=np.uint8)
    padded[:len(values)] = values
    return (padded[::2] | (padded[1::2] << 4)).tobytes()


def unpack_nibbles(raw, count):
    values = np.frombuffer(raw, dtype=np.uint8)
    result = np.empty(len(values) * 2, dtype=np.uint8)
    result[::2] = values & 15
    result[1::2] = values >> 4
    return result[:count]


def encode_field(values, *, programs=True):
    values = np.asarray(values, dtype=np.uint8)
    direct = b"\0" + pack_nibbles(values)
    if not programs:
        return direct
    x = np.arange(len(values), dtype=np.uint16)
    parameters = np.arange(256, dtype=np.uint16)
    predicted = ((parameters[:, None] // 16) * x + parameters[:, None] % 16) % 16
    mismatch = predicted != values
    best = int(mismatch.sum(1).argmin())
    locations = mismatch[best].nonzero()[0]
    # Each exception consumes one address byte and one value nibble.
    if len(locations) > 255 or 4 + len(locations) + (len(locations) + 1) // 2 >= len(direct):
        return direct
    return (bytes((1, best // 16, best % 16, len(locations)))
            + locations.astype(np.uint8).tobytes() + pack_nibbles(values[locations]))


def decode_field(raw, count):
    if raw[0] == 0:
        expected = 1 + (count + 1) // 2
        if len(raw) != expected:
            raise ValueError("invalid literal field size")
        return unpack_nibbles(raw[1:], count)
    if raw[0] != 1 or len(raw) < 4:
        raise ValueError("unknown knowledge field encoding")
    _, a, b, exceptions = raw[:4]
    if len(raw) != 4 + exceptions + (exceptions + 1) // 2 or a >= VALUES or b >= VALUES:
        raise ValueError("invalid residual encoding")
    indices = np.frombuffer(raw[4:4 + exceptions], dtype=np.uint8)
    if np.any(indices >= count) or len(np.unique(indices)) != exceptions:
        raise ValueError("invalid exception addresses")
    values = ((a * np.arange(count, dtype=np.uint16) + b) % VALUES).astype(np.uint8)
    values[indices] = unpack_nibbles(raw[4 + exceptions:], exceptions)
    return values


def page_checksum(page, payload):
    return blake2b(struct.pack("<Q", page) + payload, digest_size=16).digest()


def encode_page(values, regions, valid, *, programs=True):
    count = len(values)
    fields = [encode_field(values[:, attribute], programs=programs) for attribute in range(2)]
    fields.append(encode_field(regions, programs=programs))
    bits = np.packbits(valid.reshape(-1).astype(np.uint8), bitorder="little").tobytes()
    header = struct.pack("<HHH", *(len(item) for item in fields))
    return header + b"".join(fields) + bits


def page_payload(values, regions, valid, *, programs, page_codec):
    direct = encode_page(values, regions, valid, programs=False)
    selected = encode_page(values, regions, valid, programs=True) if programs else direct
    candidates = [b"\0" + selected]
    if page_codec in ("zlib", "adaptive"):
        candidates.append(b"\1" + zlib.compress(selected, level=9))
    if page_codec == "adaptive" and programs:
        candidates.extend((b"\0" + direct, b"\1" + zlib.compress(direct, level=9)))
    return min(candidates, key=len)


def write_memory(path, values, regions, valid=None, *, programs=True, page_codec="none"):
    """Compile training observations to a new immutable file via atomic publication."""
    path = Path(path)
    values = np.asarray(values)
    regions = np.asarray(regions)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 1 or regions.shape != (len(values),):
        raise ValueError("expected two fact values and one region for each site")
    if not np.issubdtype(values.dtype, np.integer) or not np.issubdtype(regions.dtype, np.integer):
        raise ValueError("fact values and regions must be integers")
    if np.any(values < 0) or np.any(values >= VALUES) or np.any(regions < 0) or np.any(regions >= VALUES):
        raise ValueError("fact values and regions must fit four bits")
    valid = np.ones(values.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != values.shape:
        raise ValueError("one validity bit per fact is required")
    if page_codec not in ("none", "zlib", "adaptive"):
        raise ValueError("unsupported page compressor")
    if path.exists():
        raise FileExistsError(path)
    pages = (len(values) + PAGE_SIZE - 1) // PAGE_SIZE
    offsets = [HEADER.size + (pages + 1) * 8]
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".knowledge-", delete=False) as compiled:
            pending = Path(compiled.name)
            compiled.write(HEADER.pack(MAGIC, len(values), PAGE_SIZE, pages))
            compiled.write(b"\0" * ((pages + 1) * 8))
            for page in range(pages):
                start = page * PAGE_SIZE
                stop = start + PAGE_SIZE
                payload = page_payload(values[start:stop], regions[start:stop], valid[start:stop],
                                       programs=programs, page_codec=page_codec)
                compiled.write(page_checksum(page, payload) + payload)
                offsets.append(compiled.tell())
            compiled.seek(HEADER.size)
            compiled.write(np.asarray(offsets, dtype="<u8").tobytes())
            compiled.flush()
            os.fsync(compiled.fileno())
        # An exclusive hard link publishes only a fully written file.
        os.link(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return path.stat().st_size


class ProgramMemory:
    """Read a checked page per query, retaining one decoded page in CPU memory."""

    def __init__(self, path):
        self.path = Path(path)
        self._stream = self.path.open("rb")
        try:
            self._mapped = mmap.mmap(self._stream.fileno(), 0, access=mmap.ACCESS_READ)
            magic, self.sites, self.page_size, self.pages = HEADER.unpack(self._mapped[:HEADER.size])
            self._legacy = magic == LEGACY_MAGIC
            if magic not in (MAGIC, LEGACY_MAGIC) or self.sites < 1 or self.page_size != PAGE_SIZE:
                raise ValueError("unsupported knowledge file")
            if self.pages != (self.sites + PAGE_SIZE - 1) // PAGE_SIZE:
                raise ValueError("invalid page count")
            end = HEADER.size + (self.pages + 1) * 8
            self._offsets = np.frombuffer(self._mapped[HEADER.size:end], dtype="<u8").copy()
            if len(self._offsets) != self.pages + 1 or self._offsets[0] != end or self._offsets[-1] != len(self._mapped):
                raise ValueError("invalid page offsets")
            if np.any(self._offsets[1:] <= self._offsets[:-1]):
                raise ValueError("page offsets must increase")
        except BaseException:
            if hasattr(self, "_mapped"):
                self._mapped.close()
            self._stream.close()
            raise
        self._cached_page = None
        self._decoded = None
        self._lock = RLock()

    def close(self):
        with self._lock:
            self._decoded = None
            self._mapped.close()
            self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def page(self, index):
        if index == self._cached_page:
            return self._decoded
        begin, end = map(int, self._offsets[index:index + 2])
        raw = self._mapped[begin:end]
        payload = raw[16:]
        if raw[:16] != page_checksum(index, payload):
            raise ValueError("knowledge page checksum mismatch")
        if not self._legacy:
            if payload[0] == 1:
                decoder = zlib.decompressobj()
                maximum_size = 6 + 3 * (1 + (PAGE_SIZE + 1) // 2) + (PAGE_SIZE * 2 + 7) // 8
                inflated = decoder.decompress(payload[1:], maximum_size + 1)
                if len(inflated) > maximum_size or not decoder.eof or decoder.unused_data:
                    raise ValueError("invalid compressed page size")
                payload = inflated
            elif payload[0] == 0:
                payload = payload[1:]
            else:
                raise ValueError("unsupported page compression")
        count = min(PAGE_SIZE, self.sites - index * PAGE_SIZE)
        sizes = struct.unpack("<HHH", payload[:6])
        cursor = 6
        fields = []
        for size in sizes:
            fields.append(decode_field(payload[cursor:cursor + size], count))
            cursor += size
        bit_bytes = (count * 2 + 7) // 8
        if len(payload) != cursor + bit_bytes:
            raise ValueError("invalid validity mask")
        valid = np.unpackbits(np.frombuffer(payload[cursor:], dtype=np.uint8), bitorder="little")[:count * 2]
        self._decoded = (np.stack(fields[:2], axis=1), fields[2], valid.reshape(count, 2).astype(bool))
        self._cached_page = index
        return self._decoded

    def answer(self, site, region, attribute):
        if not 0 <= site < self.sites or not 0 <= region < VALUES or attribute not in (0, 1):
            return None
        with self._lock:
            values, regions, valid = self.page(site // PAGE_SIZE)
            offset = site % PAGE_SIZE
            if not valid[offset, attribute] or regions[offset] != region:
                return None
            return int(values[offset, attribute])

    @property
    def allocated_bytes(self):
        cache = sum(item.nbytes for item in self._decoded) if self._decoded else 0
        return self._offsets.nbytes + cache


class AffineHypotheses:
    """Online finite rule identification, including an explicit contradiction state."""

    def __init__(self):
        self.parameters = np.arange(256, dtype=np.uint16)

    def observe(self, position, value):
        if not 0 <= value < VALUES:
            raise ValueError("rule observations must fit four bits")
        predictions = ((self.parameters // 16) * (position % VALUES) + self.parameters % 16) % VALUES
        self.parameters = self.parameters[predictions == value]

    def answer(self, position):
        if not len(self.parameters):
            return None
        predictions = ((self.parameters // 16) * (position % VALUES) + self.parameters % 16) % VALUES
        return int(predictions[0]) if np.all(predictions == predictions[0]) else None
