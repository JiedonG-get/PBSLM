"""Memory-mapped multi-valued graph facts indexed by algebraic retrieval codes."""

import json
from pathlib import Path

import numpy as np

from models.duplex_lm import file_sha256
from models.xor_memory import XorMemory


FORMAT = "pbslm.graph_codes.v1"


class GraphCodes:
    def __init__(self, directory, *, exact_membership=False):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_bytes())
        if self.manifest["format"] != FORMAT:
            raise ValueError("unsupported graph-code bank")
        required = ("offsets.u32", "tails.u32", "keys.u64" if exact_membership else "index.xor")
        for name in required:
            expected = self.manifest["files"][name]
            path = self.directory / name
            if path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
                raise ValueError(f"graph-code file integrity mismatch for {name}")
        self.offsets = np.memmap(self.directory / "offsets.u32", mode="r", dtype="<u4")
        self.tails = np.memmap(self.directory / "tails.u32", mode="r", dtype="<u4")
        self.exact_membership = exact_membership
        self.keys = None
        self.index = None
        if exact_membership:
            self.keys = np.memmap(self.directory / "keys.u64", mode="r", dtype="<u8")
        else:
            self.index = XorMemory(self.directory / "index.xor")
        if len(self.offsets) != self.manifest["addresses"] + 1 or int(self.offsets[-1]) != len(self.tails):
            raise ValueError("graph offsets do not match the manifest")

    def answer(self, subject, relation):
        if not 0 < subject < 1 << 32 or not 0 < relation < 1 << 20:
            return None
        key = (subject << 20) | relation
        if self.exact_membership:
            group = int(np.searchsorted(self.keys, np.uint64(key)))
            if group >= len(self.keys) or int(self.keys[group]) != key:
                return None
        else:
            group = self.index.answer(key)
            if group is None or group >= len(self.offsets) - 1:
                return None
        first, last = map(int, self.offsets[group:group + 2])
        if not 0 <= first < last <= len(self.tails):
            raise ValueError("invalid graph adjacency offset")
        return tuple(int(value) for value in self.tails[first:last])

    def close(self):
        for value in (self.offsets, self.tails, self.keys):
            if value is not None:
                value._mmap.close()
        if self.index is not None:
            self.index.close()

    def get(self, key, default=()):
        """Read adjacency by the integer entity and predicate used by RelationPaths."""
        answer = self.answer(*key)
        return answer if answer is not None else default

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
