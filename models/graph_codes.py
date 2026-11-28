"""Memory-mapped multi-valued graph facts indexed by algebraic retrieval codes."""

import json
from pathlib import Path

import numpy as np

from models.file_hash import file_sha256
from models.graph_degree_offsets import GraphDegreeOffsets
from models.graph_key_pages import GraphKeyPages
from models.graph_tail_pages import GraphTailPages
from models.xor_memory import XorMemory


FORMAT = "pbslm.graph_codes.v1"


class GraphCodes:
    def __init__(self, directory, *, exact_membership=False, packed_exact=False):
        if exact_membership and packed_exact:
            raise ValueError("select a single graph membership representation")
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_bytes())
        if self.manifest["format"] != FORMAT:
            raise ValueError("unsupported graph-code bank")
        membership_file = "keys.pages" if packed_exact else "keys.u64" if exact_membership else "index.xor"
        sparse_offsets = packed_exact and "offsets.sparse" in self.manifest["files"]
        offset_file = "offsets.sparse" if sparse_offsets else "offsets.u32"
        tail_file = "tails.pages" if packed_exact and "tails.pages" in self.manifest["files"] else "tails.u32"
        required = (offset_file, tail_file, membership_file)
        for name in required:
            expected = self.manifest["files"][name]
            path = self.directory / name
            if path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
                raise ValueError(f"graph-code file integrity mismatch for {name}")
        self.offsets = (GraphDegreeOffsets(self.directory / offset_file, self.manifest["addresses"]) if sparse_offsets
                        else np.memmap(self.directory / offset_file, mode="r", dtype="<u4"))
        self.tails = (GraphTailPages(self.directory / tail_file) if tail_file == "tails.pages"
                      else np.memmap(self.directory / tail_file, mode="r", dtype="<u4"))
        self.deployment_files = (*required, "manifest.json")
        self.exact_membership = exact_membership or packed_exact
        self.keys = None
        self.index = None
        self.packed = None
        if exact_membership:
            self.keys = np.memmap(self.directory / "keys.u64", mode="r", dtype="<u8")
        elif packed_exact:
            self.packed = GraphKeyPages(self.directory / "keys.pages")
        else:
            self.index = XorMemory(self.directory / "index.xor")
        if len(self.offsets) != self.manifest["addresses"] + 1 or int(self.offsets[-1]) != len(self.tails):
            self.close()
            raise ValueError("graph offsets do not match the manifest")
        if self.packed is not None and self.packed.count != self.manifest["addresses"]:
            self.close()
            raise ValueError("graph key pages do not match the manifest")

    def answer(self, subject, relation):
        if not 0 < subject < 1 << 32 or not 0 < relation < 1 << 20:
            return None
        key = (subject << 20) | relation
        if self.packed is not None:
            group = self.packed.find(key)
            if group is None:
                return None
        elif self.exact_membership:
            group = int(np.searchsorted(self.keys, np.uint64(key)))
            if group >= len(self.keys) or int(self.keys[group]) != key:
                return None
        else:
            group = self.index.answer(key)
            if group is None or group >= len(self.offsets) - 1:
                return None
        first, last = int(self.offsets[group]), int(self.offsets[group + 1])
        if not 0 <= first < last <= len(self.tails):
            raise ValueError("invalid graph adjacency offset")
        if isinstance(self.tails, GraphTailPages):
            return self.tails.read(first, last)
        return tuple(int(value) for value in self.tails[first:last])

    def close(self):
        if isinstance(self.offsets, GraphDegreeOffsets):
            self.offsets.close()
        else:
            self.offsets._mmap.close()
        if isinstance(self.tails, GraphTailPages):
            self.tails.close()
        else:
            self.tails._mmap.close()
        if self.keys is not None:
            self.keys._mmap.close()
        if self.index is not None:
            self.index.close()
        if self.packed is not None:
            self.packed.close()

    def get(self, key, default=()):
        """Read adjacency by the integer entity and predicate used by RelationPaths."""
        answer = self.answer(*key)
        return answer if answer is not None else default

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
