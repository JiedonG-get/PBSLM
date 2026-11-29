"""Compare random adjacency reads from whole and independently addressable compressed blocks."""

import argparse
from bisect import bisect_right
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import random
import sqlite3
from struct import Struct
from time import perf_counter_ns

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from runtime.graph_overlay_codec import decode_page, encode_page


COUNT = Struct("<I")
ENTRY = Struct("<QQI")


def build(rows, capacity):
    entries = bytearray()
    payload = bytearray()
    keys = sorted(rows)
    for start in range(0, len(keys), capacity):
        keys_in_block = keys[start:start + capacity]
        entries.extend(ENTRY.pack(*keys_in_block[0], len(payload)))
        payload.extend(encode_page({key: rows[key] for key in keys_in_block}))
    return COUNT.pack(len(entries) // ENTRY.size) + entries + payload


class IndexedOverlay:
    def __init__(self, source):
        self.source = source
        self.index = lru_cache(maxsize=24)(self.index)
        self.block = lru_cache(maxsize=24)(self.block)

    def index(self, shard):
        data = self.source[shard]
        count, = COUNT.unpack_from(data)
        end = COUNT.size + count * ENTRY.size
        entries = list(ENTRY.iter_unpack(data[COUNT.size:end]))
        positions = [(subject, relation) for subject, relation, _ in entries]
        offsets = [offset + end for _, _, offset in entries] + [len(data)]
        return positions, offsets

    def block(self, shard, block):
        _, offsets = self.index(shard)
        return decode_page(self.source[shard][offsets[block]:offsets[block + 1]])

    def lookup(self, shard, key):
        if shard not in self.source:
            return {}
        positions, _ = self.index(shard)
        block = bisect_right(positions, key) - 1
        return self.block(shard, block).get(key, {}) if block >= 0 else {}


def measure(lookup, keys, expected):
    durations = []
    for (shard, key), wanted in zip(keys, expected, strict=True):
        started = perf_counter_ns()
        returned = lookup(shard, key)
        durations.append(perf_counter_ns() - started)
        check(returned == wanted, "selective lookup has incorrect adjacency")
    return quantiles(durations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--page-shift", type=int, default=10)
    parser.add_argument("--queries", type=int, default=4096)
    args = parser.parse_args()
    if args.queries < 2:
        parser.error("provide at least two queries")
    with closing(sqlite3.connect(f"{args.database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        compressed = dict(db.execute("SELECT shard,data FROM graph_pages"))
    rows = {}
    for shard, data in compressed.items():
        rows[shard] = decode_page(data)
    present = [(shard, key) for shard, page in rows.items() for key in page]
    check(len(present) >= 16 and all(shard == subject >> args.page_shift for shard, (subject, _) in present),
          "the input database must contain at least sixteen rows at the given page shift")
    rng = random.Random(117103)
    reference = {}
    cases = {"uniform": rng.choices(present, k=args.queries),
             "clustered": [pair for start in rng.choices(range(len(present) - 15), k=args.queries // 16)
                           for pair in present[start:start + 16]]}
    for key_list in cases.values():
        for index in range(0, len(key_list), 7):
            shard, (subject, relation) = key_list[index]
            key_list[index] = shard, (subject, relation + 1000000)
    for label, key_list in cases.items():
        reference[label] = [rows[shard].get(key, {}) for shard, key in key_list]
    results = []
    cache_page = lru_cache(maxsize=24)(lambda shard: decode_page(compressed.get(shard)))
    whole = {"max_rows_per_block": max(map(len, rows.values())), "storage_bytes": sum(map(len, compressed.values())),
             "lookups": {}}
    for label, key_list in cases.items():
        cache_page.cache_clear()
        timing = measure(lambda shard, key: cache_page(shard).get(key, {}), key_list, reference[label])
        whole["lookups"][label] = {**timing, "block_reads": cache_page.cache_info().misses}
    for capacity in (8, 32, 128, 256):
        indexed = {shard: build(page, capacity) for shard, page in rows.items()}
        overlay = IndexedOverlay(indexed)
        for shard, keys in rows.items():
            for key, expected in keys.items():
                check(overlay.lookup(shard, key) == expected, "indexed shard lost a stored row")
        result = {"max_rows_per_block": capacity, "storage_bytes": sum(map(len, indexed.values())), "lookups": {}}
        for label, key_list in cases.items():
            overlay.index.cache_clear()
            overlay.block.cache_clear()
            timing = measure(overlay.lookup, key_list, reference[label])
            result["lookups"][label] = {**timing, "block_reads": overlay.block.cache_info().misses}
        results.append(result)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "report.json", {"phase": "complete", "source_database": args.database.name,
                "shards": len(rows), "rows_compared_exhaustively_per_layout": len(present),
                "queries_per_workload": {label: len(keys) for label, keys in cases.items()}, "cache_blocks": 24,
                "whole": whole, "indexed": results, "provenance": capture((
                    "evaluation/benchmark_seekable_graph_overlay.py", "runtime/graph_overlay_codec.py"))})


if __name__ == "__main__":
    main()
