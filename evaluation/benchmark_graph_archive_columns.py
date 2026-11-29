"""Measure whether reversible event columns shrink the exact portable archive."""

import argparse
import gzip
import json
import lzma
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from models.file_hash import file_sha256
from runtime.graph_overlay_codec import read_uint, write_uint
from runtime.mutable_graph import json_bytes


FIELDS = ("subject", "relation", "target")
HEADER = b"PBSGRAPH-COLUMNS\x01"


def signed(value):
    return 2 * value if value >= 0 else -2 * value - 1


def unsigned(value):
    return value // 2 if value % 2 == 0 else -(value // 2) - 1


def write_blob(stream, value):
    prefix = bytearray()
    write_uint(prefix, len(value))
    stream.write(prefix)
    stream.write(value)


def read_blob(stream):
    width, shift = 0, 0
    while True:
        raw = stream.read(1)
        check(bool(raw) and shift < 70, "invalid archived field width")
        byte = raw[0]
        width |= (byte & 127) << shift
        if byte < 128:
            break
        shift += 7
    value = stream.read(width)
    check(len(value) == width, "truncated archived field")
    return value


def pack_edits(edits):
    sources = list(dict.fromkeys(edit["source"] for edit in edits))
    source_ids = {source: index for index, source in enumerate(sources)}
    metadata = json_bytes([len(edits), sources])
    values = bytearray()
    for field in FIELDS:
        previous = 0
        for edit in edits:
            current = edit[field]
            write_uint(values, signed(current - previous))
            previous = current
    for edit in edits:
        write_uint(values, source_ids[edit["source"]] * 2 + edit["present"])
    return metadata, values


def unpack_edits(metadata, values):
    count, sources = json.loads(metadata)
    edits = [{} for _ in range(count)]
    offset = 0
    for field in FIELDS:
        previous = 0
        for edit in edits:
            encoded, offset = read_uint(values, offset)
            previous += unsigned(encoded)
            edit[field] = previous
    for edit in edits:
        encoded, offset = read_uint(values, offset)
        edit.update(source=sources[encoded // 2], present=bool(encoded & 1))
    check(offset == len(values), "unexpected column data")
    return edits


def encode(original, output):
    with gzip.open(original, "rb") as source, lzma.open(output, "wb", preset=6) as target:
        target.write(HEADER)
        for raw in source:
            record = json.loads(raw)
            if record[0] == "event" and set(record[3]) == {"edits"}:
                header, values = pack_edits(record[3]["edits"])
                target.write(b"E")
                write_blob(target, json_bytes(record[:3]))
                write_blob(target, header)
                write_blob(target, values)
            else:
                target.write(b"J")
                write_blob(target, raw)


def recovered_records(converted):
    with lzma.open(converted, "rb") as packed:
        check(packed.read(len(HEADER)) == HEADER, "archive header differs")
        while kind := packed.read(1):
            if kind == b"E":
                base = json.loads(read_blob(packed))
                edit_list = unpack_edits(read_blob(packed), read_blob(packed))
                raw = json_bytes([*base, {"edits": edit_list}]) + b"\n"
                yield raw, len(edit_list)
            else:
                check(kind == b"J", "archive record type differs")
                yield read_blob(packed), 0


def validate(original, converted):
    count, edits, raw_bytes = 0, 0, 0
    with gzip.open(original, "rb") as source:
        for expected, (raw, edit_count) in zip(source, recovered_records(converted), strict=True):
            check(raw == expected, "archive record changed after exact reconstruction")
            count += 1
            edits += edit_count
            raw_bytes += len(raw)
    return {"jsonl_records": count, "source_edits": edits, "uncompressed_bytes": raw_bytes}


def recover(converted, output):
    with TemporaryDirectory(dir=output.parent) as work:
        pending = Path(work) / "recovered.gz"
        with pending.open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as archive:
            for raw, _ in recovered_records(converted):
                archive.write(raw)
        output.hardlink_to(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--recover", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.recover is not None:
        recover(args.recover, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "graph.columns.xz"
    baseline = args.output / "graph.jsonl.xz"
    started = perf_counter()
    encode(args.archive, output)
    encode_seconds = perf_counter() - started
    started = perf_counter()
    recovered = validate(args.archive, output)
    roundtrip_seconds = perf_counter() - started
    started = perf_counter()
    with gzip.open(args.archive, "rb") as source, lzma.open(baseline, "wb", preset=6) as target:
        for raw in source:
            target.write(raw)
    atomic_json(args.output / "report.json", {
        "phase": "complete", "input_sha256": file_sha256(args.archive),
        "bytes": {"jsonl_gzip": args.archive.stat().st_size, "jsonl_xz": baseline.stat().st_size,
                  "columns_xz": output.stat().st_size},
        "columns_sha256": file_sha256(output), "recovered_exactly": recovered,
        "encode_seconds": encode_seconds, "validate_seconds": roundtrip_seconds,
        "plain_xz_encode_seconds": perf_counter() - started,
        "provenance": capture(("evaluation/benchmark_graph_archive_columns.py", "runtime/graph_archive.py",
                               "runtime/graph_overlay_codec.py")),
    })


if __name__ == "__main__":
    main()
