"""Lossless random access to separately compressed graph object pages."""

from functools import lru_cache
import struct
import zlib

import numpy as np


MAGIC = b"PBSTAIL1"
HEADER = struct.Struct("<8sIQ")
OFFSET = np.dtype("<u8")


def write_tail_pages(path, tails, *, page_size):
    if not 32 <= page_size <= 65536 or len(tails) == 0:
        raise ValueError("tail pages require a nonempty object sequence and 32 to 65536 objects per page")
    pages = (len(tails) + page_size - 1) // page_size
    offsets = np.empty(pages + 1, dtype=OFFSET)
    with path.open("xb") as stream:
        stream.write(HEADER.pack(MAGIC, page_size, len(tails)))
        stream.seek(HEADER.size + offsets.nbytes)
        for index, first in enumerate(range(0, len(tails), page_size)):
            offsets[index] = stream.tell()
            stream.write(zlib.compress(tails[first:first + page_size].astype("<u4", copy=False).tobytes(), level=3))
        offsets[-1] = stream.tell()
        stream.seek(HEADER.size)
        stream.write(offsets.tobytes())
    with GraphTailPages(path) as restored:
        for index, start in enumerate(range(0, len(tails), page_size)):
            if not np.array_equal(tails[start:start + page_size], restored._page(index)):
                raise ValueError(f"decoded graph objects differ in page {index}")


class GraphTailPages:
    def __init__(self, path):
        with path.open("rb") as stream:
            header = stream.read(HEADER.size)
            if len(header) != HEADER.size:
                raise ValueError("truncated object-page header")
            magic, self.page_size, self.count = HEADER.unpack(header)
        if magic != MAGIC or not 32 <= self.page_size <= 65536 or self.count == 0:
            raise ValueError("invalid graph object-page header")
        pages = (self.count + self.page_size - 1) // self.page_size
        directory_end = HEADER.size + (pages + 1) * OFFSET.itemsize
        self._contents = np.memmap(path, mode="r", dtype=np.uint8)
        try:
            if directory_end >= len(self._contents):
                raise ValueError("truncated graph object pages")
            self.offsets = self._contents[HEADER.size:directory_end].view(OFFSET).copy()
            if (self.offsets[0] != directory_end or self.offsets[-1] != len(self._contents)
                    or np.any(self.offsets[1:] <= self.offsets[:-1])):
                raise ValueError("invalid graph object-page offsets")
        except ValueError:
            self._contents._mmap.close()
            raise
        self._page = lru_cache(maxsize=32)(self._page)

    def _page(self, index):
        start, end = map(int, self.offsets[index:index + 2])
        count = min(self.page_size, self.count - index * self.page_size)
        decoded = zlib.decompress(self._contents[start:end])
        if len(decoded) != count * 4:
            raise ValueError("decoded graph object-page length differs from its directory")
        return np.frombuffer(decoded, dtype="<u4")

    def read(self, first, last):
        if not 0 <= first < last <= self.count:
            raise ValueError("invalid graph object range")
        first_page, first_index = divmod(first, self.page_size)
        last_page, last_index = divmod(last - 1, self.page_size)
        if first_page == last_page:
            return tuple(map(int, self._page(first_page)[first_index:last_index + 1]))
        values = list(map(int, self._page(first_page)[first_index:]))
        for page in range(first_page + 1, last_page):
            values.extend(map(int, self._page(page)))
        values.extend(map(int, self._page(last_page)[:last_index + 1]))
        return tuple(values)

    def __len__(self):
        return self.count

    def close(self):
        self._page.cache_clear()
        self._contents._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
