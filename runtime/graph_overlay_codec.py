"""Lossless row-oriented coding for a mutable graph shard."""

import struct
import zlib


RECORD = struct.Struct("<QQQB")
ROW_HEADER = b"\x01"


def write_uint(buffer, value):
    while value >= 128:
        buffer.append((value & 127) | 128)
        value >>= 7
    buffer.append(value)


def read_uint(raw, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset == len(raw):
            raise ValueError("truncated graph integer")
        byte = raw[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError("graph integer exceeded its bit width")


def encode_fixed(rows):
    raw = bytearray()
    for (subject, relation), patch in sorted(rows.items()):
        for target, present in sorted(patch.items()):
            raw.extend(RECORD.pack(subject, relation, target, present))
    return zlib.compress(raw, level=3)


def encode_rows(rows):
    raw = bytearray()
    previous_subject = 0
    write_uint(raw, len(rows))
    for (subject, relation), patch in sorted(rows.items()):
        write_uint(raw, subject - previous_subject)
        previous_subject = subject
        write_uint(raw, relation)
        write_uint(raw, len(patch))
        previous_target = 0
        for target, present in sorted(patch.items()):
            write_uint(raw, ((target - previous_target) << 1) | present)
            previous_target = target
    return ROW_HEADER + zlib.compress(raw, level=3)


def decode_rows(raw):
    size, offset = read_uint(raw, 0)
    subject = 0
    rows = {}
    for _ in range(size):
        step, offset = read_uint(raw, offset)
        subject += step
        relation, offset = read_uint(raw, offset)
        count, offset = read_uint(raw, offset)
        row = {}
        target = 0
        for _ in range(count):
            packed, offset = read_uint(raw, offset)
            delta = packed >> 1
            if not delta:
                raise ValueError("target deltas must be positive")
            target += delta
            row[target] = bool(packed & 1)
        key = subject, relation
        if not all(0 < number < 1 << 63 for number in (subject, relation, target)) or not row or key in rows:
            raise ValueError("invalid graph row")
        rows[key] = row
    if offset != len(raw):
        raise ValueError("unexpected trailing graph data")
    return rows


def decode_page(blob):
    if blob is None:
        return {}
    if blob.startswith(ROW_HEADER):
        return decode_rows(zlib.decompress(blob[1:]))
    rows = {}
    for subject, relation, target, present in RECORD.iter_unpack(zlib.decompress(blob)):
        rows.setdefault((subject, relation), {})[target] = bool(present)
    return rows


def encode_page(rows):
    """Choose the shorter of the fixed and row-oriented exact representations."""
    return min((encode_fixed(rows), encode_rows(rows)), key=len)
