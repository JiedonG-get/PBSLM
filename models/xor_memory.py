"""A bit-packed GF(2) retrieval code for arbitrary 64-bit fact addresses."""

from hashlib import blake2b
import mmap
import os
from pathlib import Path
import struct
import tempfile

import numpy as np


LEGACY_MAGIC = b"PBSXOR01"
MAGIC = b"PBSXOR02"
LEGACY_HEADER = struct.Struct("<8sQIIQ")
HEADER = struct.Struct("<8sQIIIQ")


def mix64(values):
    with np.errstate(over="ignore"):
        values = np.asarray(values, dtype=np.uint64)
        values = (values ^ (values >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        values = (values ^ (values >> 27)) * np.uint64(0x94D049BB133111EB)
        return values ^ (values >> 31)


def coordinates(keys, seed, block):
    hashed = mix64(np.asarray(keys, dtype=np.uint64) ^ np.uint64(seed))
    first = hashed % block
    second = ((hashed >> 21) | (hashed << 43)) % block + block
    third = ((hashed >> 42) | (hashed << 22)) % block + block * 2
    return np.stack((first, second, third), axis=-1).astype(np.uint32)


def tags(keys, seed, bits):
    independent = np.uint64(seed) ^ np.uint64(0x9E3779B97F4A7C15)
    return (mix64(np.asarray(keys, dtype=np.uint64) ^ independent) & ((1 << bits) - 1)).astype(np.uint32)


def peel(positions, cells):
    degree = np.zeros(cells, dtype=np.uint32)
    incident = np.zeros(cells, dtype=np.uint32)
    indices = np.arange(len(positions), dtype=np.uint32) + 1
    for column in positions.T:
        np.add.at(degree, column, 1)
        np.bitwise_xor.at(incident, column, indices)
    queue = np.flatnonzero(degree == 1).tolist()
    edges = np.empty(len(positions), dtype=np.uint32)
    vertices = np.empty(len(positions), dtype=np.uint32)
    count = 0
    while queue:
        vertex = queue.pop()
        if degree[vertex] != 1:
            continue
        edge = int(incident[vertex]) - 1
        edges[count], vertices[count] = edge, vertex
        count += 1
        for other in positions[edge]:
            degree[other] -= 1
            incident[other] ^= edge + 1
            if degree[other] == 1:
                queue.append(int(other))
    return (edges, vertices) if count == len(positions) else None


def pack_codes(codes, bits):
    result = bytearray()
    shifts = np.arange(bits, dtype=np.uint32)
    for begin in range(0, len(codes), 65536):
        binary = ((codes[begin:begin + 65536, None] >> shifts) & 1).astype(np.uint8)
        result.extend(np.packbits(binary.ravel(), bitorder="little").tobytes())
    return bytes(result)


def write_xor_memory(path, keys, values, *, fingerprint_bits=12, value_bits=4, seed=1933):
    path = Path(path)
    keys = np.asarray(keys)
    values = np.asarray(values)
    if keys.ndim != 1 or values.shape != keys.shape or not 0 < len(keys) < (1 << 32):
        raise ValueError("expected one value per nonempty 64-bit address")
    if keys.dtype != np.uint64 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("expected uint64 keys and integer values")
    if not 1 <= value_bits <= 31 or not 1 <= fingerprint_bits <= 31 or value_bits + fingerprint_bits > 32:
        raise ValueError("values and fingerprints must fit a 32-bit code word")
    if np.any(values < 0) or np.any(values >= (1 << value_bits)):
        raise ValueError("invalid fact values or fingerprint width")
    if len(np.unique(keys)) != len(keys):
        raise ValueError("fact addresses must be unique")
    if path.exists():
        raise FileExistsError(path)
    block = max(3, (int(len(keys) * 1.30) + 32 + 2) // 3)
    if block * 3 >= (1 << 32):
        raise ValueError("retrieval code exceeds the uint32 address range")
    rng = np.random.default_rng(seed)
    for attempt in range(32):
        chosen = int(rng.integers(0, 1 << 63))
        positions = coordinates(keys, chosen, block)
        order = peel(positions, block * 3)
        if order is not None:
            break
    else:
        raise RuntimeError("could not construct an acyclic retrieval code")
    targets = (tags(keys, chosen, fingerprint_bits) << value_bits) | values.astype(np.uint32)
    weights = np.zeros(block * 3, dtype=np.uint32)
    edges, vertices = order
    for edge, vertex in zip(edges[::-1], vertices[::-1], strict=True):
        first, second, third = positions[edge]
        weights[vertex] = targets[edge] ^ weights[first] ^ weights[second] ^ weights[third]
    if not np.array_equal(weights[positions[:, 0]] ^ weights[positions[:, 1]] ^ weights[positions[:, 2]], targets):
        raise AssertionError("retrieval constraints were not solved exactly")
    bits = fingerprint_bits + value_bits
    header = HEADER.pack(MAGIC, len(keys), block, bits, value_bits, chosen)
    body = header + pack_codes(weights, bits)
    checksum = blake2b(body, digest_size=32).digest()
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".xor-memory-", delete=False) as output:
            pending = Path(output.name)
            output.write(body + checksum)
            output.flush()
            os.fsync(output.fileno())
        os.link(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return {"entries": len(keys), "cells": block * 3, "fingerprint_bits": fingerprint_bits, "value_bits": value_bits,
            "file_bytes": path.stat().st_size, "construction_attempts": attempt + 1, "seed": chosen}


class XorMemory:
    def __init__(self, path):
        self.path = Path(path)
        self._file = self.path.open("rb")
        try:
            self._mapped = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            checksum = blake2b(digest_size=32)
            for start in range(0, len(self._mapped) - 32, 1024 * 1024):
                checksum.update(self._mapped[start:min(start + 1024 * 1024, len(self._mapped) - 32)])
            if checksum.digest() != self._mapped[-32:]:
                raise ValueError("retrieval code checksum mismatch")
            magic = self._mapped[:8]
            if magic == LEGACY_MAGIC:
                _, self.entries, self.block, self.bits, self.seed = LEGACY_HEADER.unpack(self._mapped[:LEGACY_HEADER.size])
                self.value_bits = 4
                self._header_size = LEGACY_HEADER.size
            elif magic == MAGIC:
                _, self.entries, self.block, self.bits, self.value_bits, self.seed = HEADER.unpack(self._mapped[:HEADER.size])
                self._header_size = HEADER.size
            else:
                raise ValueError("unsupported retrieval code format")
            if not 1 <= self.value_bits < self.bits <= 32 or self.block < 3:
                raise ValueError("invalid retrieval code header")
            if len(self._mapped) != self._header_size + (self.block * 3 * self.bits + 7) // 8 + 32:
                raise ValueError("invalid packed retrieval code size")
        except BaseException:
            if hasattr(self, "_mapped"):
                self._mapped.close()
            self._file.close()
            raise

    def close(self):
        self._mapped.close()
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _cell(self, index):
        offset = index * self.bits
        begin = self._header_size + offset // 8
        # A 32-bit value at an arbitrary bit offset fits in five bytes.
        return (int.from_bytes(self._mapped[begin:begin + 5], "little") >> (offset % 8)) & ((1 << self.bits) - 1)

    def answer(self, key):
        if not 0 <= key < (1 << 64):
            return None
        positions = coordinates(np.array([key], dtype=np.uint64), self.seed, self.block)[0]
        value = self._cell(int(positions[0])) ^ self._cell(int(positions[1])) ^ self._cell(int(positions[2]))
        fingerprint = int(tags(np.array([key], dtype=np.uint64), self.seed, self.bits - self.value_bits)[0])
        return value & ((1 << self.value_bits) - 1) if value >> self.value_bits == fingerprint else None
