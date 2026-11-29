"""Exact evidence sets stored as locally encoded pages of binary integers."""

from dataclasses import dataclass
from struct import Struct
import zlib


PAGE_BITS = 4096
PAGE_BYTES = PAGE_BITS // 8
HEADER = Struct("<4sII")
RECORD = Struct("<IHB")
OFFSET = Struct("<H")
MAGIC = b"PBB1"


def indexes(bits):
    """Decode set-bit positions in increasing order."""
    if bits < 0:
        raise ValueError("bit positions require a nonnegative integer")
    while bits:
        lowest = bits & -bits
        yield lowest.bit_length() - 1
        bits ^= lowest


def encode_page(bits):
    raw = bits.to_bytes(PAGE_BYTES, "little")
    compressed = zlib.compress(raw, level=1)
    # Sparse pages carry exact positions. Dense pages use bit packing or compressed bytes.
    if bits.bit_count() * 2 < min(len(raw), len(compressed)):
        return 0, b"".join(index.to_bytes(2, "little") for index in indexes(bits))
    return (2, compressed) if len(compressed) < len(raw) else (1, raw)


def decode_page(mode, payload):
    if mode == 0:
        if not payload or len(payload) % 2:
            raise ValueError("invalid sparse page")
        bits, previous = 0, -1
        for (offset,) in OFFSET.iter_unpack(payload):
            if not previous < offset < PAGE_BITS:
                raise ValueError("sparse page offsets must be increasing and fit the page")
            bits |= 1 << offset
            previous = offset
        return bits
    if mode == 2:
        inflater = zlib.decompressobj()
        try:
            payload = inflater.decompress(payload, PAGE_BYTES + 1)
        except zlib.error as error:
            raise ValueError("invalid compressed page") from error
        if not inflater.eof or inflater.unused_data:
            raise ValueError("invalid compressed page")
    if mode not in (1, 2) or len(payload) != PAGE_BYTES:
        raise ValueError("invalid dense page")
    return int.from_bytes(payload, "little")


@dataclass(frozen=True)
class BitEvidence:
    """A set of evidence addresses in a declared finite universe."""

    size: int
    pages: tuple

    @classmethod
    def from_indexes(cls, size, positions):
        if not 0 <= size <= 0xFFFFFFFF:
            raise ValueError("universe must fit the file format")
        pages = {}
        for position in positions:
            position = int(position)
            if not 0 <= position < size:
                raise ValueError("address falls outside the universe")
            key, offset = divmod(position, PAGE_BITS)
            pages[key] = pages.get(key, 0) | (1 << offset)
        return cls(size, tuple(sorted(pages.items())))

    def positions(self):
        for page, bits in self.pages:
            yield from (page * PAGE_BITS + index for index in indexes(bits))

    def count(self):
        return sum(bits.bit_count() for _, bits in self.pages)

    def _combine(self, other, operation):
        if self.size != other.size:
            raise ValueError("evidence sets have different address universes")
        left, right = dict(self.pages), dict(other.pages)
        keys = left.keys() & right.keys() if operation == "and" else left.keys() | right.keys()
        pages = []
        for key in sorted(keys):
            first, second = left.get(key, 0), right.get(key, 0)
            bits = (first & second) if operation == "and" else (first ^ second)
            if bits:
                pages.append((key, bits))
        return BitEvidence(self.size, tuple(pages))

    def __and__(self, other):
        return self._combine(other, "and")

    def __xor__(self, other):
        return self._combine(other, "xor")

    def dumps(self):
        output = bytearray(HEADER.pack(MAGIC, self.size, len(self.pages)))
        for page, bits in self.pages:
            mode, payload = encode_page(bits)
            output.extend(RECORD.pack(page, len(payload), mode))
            output.extend(payload)
        return bytes(output)

    @classmethod
    def loads(cls, data):
        if len(data) < HEADER.size:
            raise ValueError("missing bit evidence header")
        magic, size, count = HEADER.unpack_from(data)
        if magic != MAGIC or count > (size + PAGE_BITS - 1) // PAGE_BITS:
            raise ValueError("invalid bit evidence header")
        cursor = HEADER.size
        pages, previous = [], -1
        for _ in range(count):
            if cursor + RECORD.size > len(data):
                raise ValueError("truncated bit evidence record")
            page, length, mode = RECORD.unpack_from(data, cursor)
            cursor += RECORD.size
            if page <= previous or page * PAGE_BITS >= size or cursor + length > len(data):
                raise ValueError("invalid bit evidence record")
            bits = decode_page(mode, data[cursor:cursor + length])
            if not bits or page * PAGE_BITS + bits.bit_length() > size:
                raise ValueError("bit evidence page lies outside its universe")
            pages.append((page, bits))
            previous = page
            cursor += length
        if cursor != len(data):
            raise ValueError("trailing bytes in bit evidence file")
        return cls(size, tuple(pages))


def near(bits, width):
    """Return positions within the fixed token-distance of any input bit."""
    if bits < 0 or width < 0:
        raise ValueError("bit masks and distances must be nonnegative")
    result = bits
    for offset in range(1, width + 1):
        result |= (bits << offset) | (bits >> offset)
    return result
