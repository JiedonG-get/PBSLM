"""Exact lookup of sorted graph keys using independently compressed delta pages."""

from functools import lru_cache
import struct
import zlib

import numpy as np


PAGE_MAGIC = b"PBSKEY1\0"
HEADER = struct.Struct("<8sIQ")
DIRECTORY = np.dtype([("anchor", "<u8"), ("offset", "<u8")])


def write_key_pages(path, keys, *, page_size=128):
    if not 8 <= page_size <= 1024 or len(keys) == 0:
        raise ValueError("key pages require a nonempty key sequence and 8 to 1024 keys per page")
    if np.any(keys[1:] <= keys[:-1]):
        raise ValueError("graph keys must be strictly increasing")
    pages = (len(keys) + page_size - 1) // page_size
    directory = np.empty(pages, dtype=DIRECTORY)
    with path.open("xb") as stream:
        stream.write(HEADER.pack(PAGE_MAGIC, page_size, len(keys)))
        stream.seek(HEADER.size + directory.nbytes)
        for index, start in enumerate(range(0, len(keys), page_size)):
            window = keys[start:start + page_size]
            directory[index] = window[0], stream.tell()
            if len(window) > 1:
                deltas = np.diff(window).astype("<u8", copy=False).view(np.uint8)
                stream.write(zlib.compress(deltas.reshape(-1, 8).T.tobytes(), level=3))
        stream.seek(HEADER.size)
        stream.write(directory.tobytes())
    with GraphKeyPages(path) as restored:
        for index, start in enumerate(range(0, len(keys), page_size)):
            if not np.array_equal(keys[start:start + page_size], restored.page(index)):
                raise ValueError(f"encoded keys differ in page {index}")


class GraphKeyPages:
    def __init__(self, path):
        with path.open("rb") as stream:
            magic, self.page_size, self.count = HEADER.unpack(stream.read(HEADER.size))
        if magic != PAGE_MAGIC or not 8 <= self.page_size <= 1024 or self.count == 0:
            raise ValueError("invalid graph key-page header")
        pages = (self.count + self.page_size - 1) // self.page_size
        directory_end = HEADER.size + pages * DIRECTORY.itemsize
        self._contents = np.memmap(path, mode="r", dtype=np.uint8)
        if directory_end > len(self._contents):
            self.close()
            raise ValueError("truncated graph key-page directory")
        directory = self._contents[HEADER.size:directory_end].view(DIRECTORY)
        self.anchors = directory["anchor"].copy()
        self.offsets = directory["offset"].copy()
        if (int(self.offsets[0]) != directory_end or int(self.offsets[-1]) > len(self._contents)
                or np.any(self.offsets[1:] <= self.offsets[:-1]) or np.any(self.anchors[1:] <= self.anchors[:-1])):
            self.close()
            raise ValueError("invalid key-page anchors or offsets")
        self.page = lru_cache(maxsize=32)(self.page)

    def page(self, index):
        count = min(self.page_size, self.count - index * self.page_size)
        values = np.empty(count, dtype="<u8")
        values[0] = self.anchors[index]
        if count > 1:
            start = int(self.offsets[index])
            end = int(self.offsets[index + 1]) if index + 1 < len(self.offsets) else len(self._contents)
            raw = zlib.decompress(self._contents[start:end])
            if len(raw) != (count - 1) * 8:
                raise ValueError("decoded graph key-page length differs from its directory")
            deltas = np.frombuffer(raw, dtype=np.uint8).reshape(8, -1).T.copy().view("<u8").ravel()
            values[1:] = self.anchors[index] + deltas.cumsum(dtype=np.uint64)
        return values

    def find(self, key):
        key = np.uint64(key)
        index = int(np.searchsorted(self.anchors, key, side="right")) - 1
        if index < 0:
            return None
        entries = self.page(index)
        position = int(np.searchsorted(entries, key))
        if position == len(entries) or entries[position] != key:
            return None
        return index * self.page_size + position

    def close(self):
        clear = getattr(self.page, "cache_clear", None)
        if clear is not None:
            clear()
        self._contents._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
