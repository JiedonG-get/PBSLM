"""Measure whether reversible event columns shrink the exact portable archive."""

import argparse
import gzip
from hashlib import sha256
import json
import lzma
from pathlib import Path
import random
from struct import Struct
from tempfile import TemporaryDirectory
from time import perf_counter

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from models.file_hash import file_sha256
from runtime.graph_overlay_codec import read_uint, write_uint
from runtime.mutable_graph import json_bytes


FIELDS = ("subject", "relation", "target")
HEADER = b"PBSGRAPH-COLUMNS\x01"
DENSE_HEADER = b"PBSGRAPH-COLUMNS\x02"
ENTITY_ID = Struct("<Q")


def relabel_archive(original, output, seed):
    rng = random.Random(seed)
    mapping = {}
    used = set()
    digest = sha256()

    def relabel(value):
        if value not in mapping:
            replacement = rng.randrange(1, 1 << 62)
            while replacement in used:
                replacement = rng.randrange(1, 1 << 62)
            used.add(replacement)
            mapping[value] = replacement
        return mapping[value]

    with gzip.open(original, "rb") as original_stream, output.open("xb") as stream, \
            gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as archive:
        for raw in original_stream:
            record = json.loads(raw)
            check(record[0] != "entity", "relabeling control requires an archive with explicit integer IDs only")
            if record[0] == "event":
                for edit in record[3].get("edits", ()):
                    edit["subject"] = relabel(edit["subject"])
                    edit["target"] = relabel(edit["target"])
                raw = json_bytes(record) + b"\n"
            if record[0] == "footer":
                record[1]["sha256"] = digest.hexdigest()
                raw = json_bytes(record) + b"\n"
            else:
                digest.update(raw)
            archive.write(raw)
    return len(mapping)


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


def encode(original, output, *, dense_ids=False):
    dense = {}
    with gzip.open(original, "rb") as source, lzma.open(output, "wb", preset=6) as target:
        target.write(DENSE_HEADER if dense_ids else HEADER)
        for raw in source:
            record = json.loads(raw)
            if record[0] == "event" and set(record[3]) == {"edits"}:
                edits = record[3]["edits"]
                if dense_ids:
                    new_ids = bytearray()
                    for edit in edits:
                        for field in ("subject", "target"):
                            identity = edit[field]
                            if identity not in dense:
                                new_ids.extend(ENTITY_ID.pack(identity))
                                dense[identity] = len(dense) + 1
                            edit[field] = dense[identity]
                    if new_ids:
                        target.write(b"D")
                        write_blob(target, new_ids)
                header, values = pack_edits(edits)
                target.write(b"E")
                write_blob(target, json_bytes(record[:3]))
                write_blob(target, header)
                write_blob(target, values)
            else:
                target.write(b"J")
                write_blob(target, raw)
    return len(dense)


def recovered_records(converted):
    ids = [0]
    with lzma.open(converted, "rb") as packed:
        header = packed.read(len(HEADER))
        check(header in (HEADER, DENSE_HEADER), "archive header differs")
        while kind := packed.read(1):
            if kind == b"E":
                base = json.loads(read_blob(packed))
                edit_list = unpack_edits(read_blob(packed), read_blob(packed))
                if header == DENSE_HEADER:
                    for edit in edit_list:
                        for field in ("subject", "target"):
                            edit[field] = ids[edit[field]]
                raw = json_bytes([*base, {"edits": edit_list}]) + b"\n"
                yield raw, len(edit_list)
            elif kind == b"D" and header == DENSE_HEADER:
                ids.extend(value for value, in ENTITY_ID.iter_unpack(read_blob(packed)))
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
    parser.add_argument("--relabel-seed", type=int)
    parser.add_argument("--dense-ids", action="store_true")
    args = parser.parse_args()
    if args.recover is not None:
        recover(args.recover, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "graph.columns.xz"
    baseline = args.output / "graph.jsonl.xz"
    relabeled = None
    original = args.archive
    if args.relabel_seed is not None:
        original = args.output / "relabelled.jsonl.gz"
        relabeled = {"seed": args.relabel_seed, "identities": relabel_archive(args.archive, original, args.relabel_seed)}
    started = perf_counter()
    dense_count = encode(original, output, dense_ids=args.dense_ids)
    encode_seconds = perf_counter() - started
    started = perf_counter()
    recovered = validate(original, output)
    roundtrip_seconds = perf_counter() - started
    started = perf_counter()
    with gzip.open(original, "rb") as source, lzma.open(baseline, "wb", preset=6) as target:
        for raw in source:
            target.write(raw)
    atomic_json(args.output / "report.json", {
        "phase": "complete", "input_sha256": file_sha256(original),
        "input_before_relabeling_sha256": file_sha256(args.archive), "relabeling": relabeled, "dense_id_entries": dense_count,
        "bytes": {"jsonl_gzip": original.stat().st_size, "jsonl_xz": baseline.stat().st_size,
                  "columns_xz": output.stat().st_size},
        "columns_sha256": file_sha256(output), "recovered_exactly": recovered,
        "encode_seconds": encode_seconds, "validate_seconds": roundtrip_seconds,
        "plain_xz_encode_seconds": perf_counter() - started,
        "provenance": capture(("evaluation/benchmark_graph_archive_columns.py", "runtime/graph_archive.py",
                               "runtime/graph_overlay_codec.py")),
    })


if __name__ == "__main__":
    main()
