"""Exact adjacency offsets represented as a unit slope and sparse excess degrees."""

from pathlib import Path

import numpy as np


ENTRY = np.dtype([("group", "<u4"), ("cumulative_extra", "<u4")])


def write_degree_offsets(path, offsets):
    if len(offsets) < 2 or offsets[0] != 0 or np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("every graph key must have a nonempty adjacency list")
    indices = np.flatnonzero(np.diff(offsets) > 1)
    entries = np.empty(len(indices), dtype=ENTRY)
    entries["group"] = indices
    entries["cumulative_extra"] = offsets[indices + 1] - (indices + 1)
    with Path(path).open("xb") as stream:
        entries.tofile(stream)
    with GraphDegreeOffsets(path, len(offsets) - 1) as restored:
        for first in range(0, len(offsets), 65536):
            positions = np.arange(first, min(len(offsets), first + 65536), dtype=np.uint32)
            rebuilt = restored.read(positions)
            if not np.array_equal(rebuilt, offsets[first:first + len(positions)]):
                raise ValueError("sparse adjacency offsets differ from the source")


class GraphDegreeOffsets:
    def __init__(self, path, count):
        self.count = count
        size = Path(path).stat().st_size
        if size % ENTRY.itemsize:
            raise ValueError("invalid sparse adjacency offset length")
        self._entries = np.memmap(path, mode="r", dtype=ENTRY) if size else np.empty(0, dtype=ENTRY)
        self.groups = self._entries["group"].copy()
        self.extras = self._entries["cumulative_extra"].copy()
        if size and (int(self.groups[-1]) >= count or not self.extras[0]
                     or np.any(self.groups[1:] <= self.groups[:-1]) or np.any(self.extras[1:] <= self.extras[:-1])):
            self.close()
            raise ValueError("sparse adjacency groups or cumulative degrees are invalid")

    def __len__(self):
        return self.count + 1

    def __getitem__(self, position):
        if position == -1:
            position = self.count
        if not 0 <= position <= self.count:
            raise IndexError(position)
        index = int(np.searchsorted(self.groups, np.uint32(position))) - 1
        return position + (int(self.extras[index]) if index >= 0 else 0)

    def read(self, positions):
        """Resolve a batch of adjacency boundaries without expanding the entire directory."""
        if np.any(positions < 0) or np.any(positions > self.count):
            raise IndexError("graph boundary outside the stored directory")
        if not self.groups.size:
            return positions.copy()
        indices = np.searchsorted(self.groups, positions) - 1
        return positions + np.where(indices >= 0, self.extras[indices], 0)

    def close(self):
        if isinstance(self._entries, np.memmap):
            self._entries._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
