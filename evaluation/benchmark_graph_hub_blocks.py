"""Measure compressed updates when a single relation has many targets."""

import argparse
from pathlib import Path
import random
import sqlite3
from contextlib import closing
from time import perf_counter_ns

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from runtime.graph_overlay_codec import decode_page, encode_page


ROW = (1, 1)


def run(path, targets, edits, shift):
    blocks = {}
    for target in targets:
        blocks.setdefault(target >> shift, {})[target] = True
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE blocks (id INTEGER PRIMARY KEY, payload BLOB NOT NULL)")
        connection.executemany("INSERT INTO blocks VALUES (?,?)",
                               ((key, encode_page({ROW: rows})) for key, rows in blocks.items()))
        connection.commit()
    del blocks

    expected = set(targets)
    timings = []
    bytes_written = []
    with closing(sqlite3.connect(path)) as connection:
        for target, present in edits:
            start = perf_counter_ns()
            with connection:
                key = target >> shift
                record = connection.execute("SELECT payload FROM blocks WHERE id=?", (key,)).fetchone()
                state = decode_page(record[0] if record else None).get(ROW, {})
                if present:
                    state[target] = True
                else:
                    del state[target]
                if state:
                    payload = encode_page({ROW: state})
                    connection.execute("INSERT OR REPLACE INTO blocks VALUES (?,?)", (key, payload))
                else:
                    payload = b""
                    connection.execute("DELETE FROM blocks WHERE id=?", (key,))
            timings.append(perf_counter_ns() - start)
            bytes_written.append(len(payload))
            if present:
                expected.add(target)
            else:
                expected.remove(target)

    recovered = set()
    start = perf_counter_ns()
    total_bytes = 0
    with closing(sqlite3.connect(path)) as connection:
        count = 0
        for key, payload in connection.execute("SELECT id,payload FROM blocks"):
            row = decode_page(payload)[ROW]
            check(all(value and target >> shift == key for target, value in row.items()), "target has an invalid location")
            recovered.update(row)
            total_bytes += len(payload)
            count += 1
    elapsed = (perf_counter_ns() - start) / 1e6
    check(recovered == expected, "the reopened hub differs from the exact reference set")
    return {"target_shift": shift, "blocks": count, "exact_targets": len(recovered),
            "block_bytes": total_bytes, "database_bytes": path.stat().st_size,
            "rewrite_bytes_total": sum(bytes_written), "rewrite_bytes_max": max(bytes_written),
            "committed_edit_latency": quantiles(timings), "full_row_decode_and_check_ms": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--degree", type=int, default=100000)
    parser.add_argument("--edit-count", type=int, default=256)
    args = parser.parse_args()
    if not 2 <= args.edit_count <= args.degree < (1 << 22) - args.edit_count:
        parser.error("use at least two edits, with enough unused IDs for insertions")
    args.output.mkdir(parents=True, exist_ok=False)
    seed = 115459
    rng = random.Random(seed)
    targets = rng.sample(range(1, 1 << 22), args.degree)
    old = rng.sample(targets, args.edit_count // 2)
    present = set(targets)
    added = []
    while len(added) < args.edit_count - len(old):
        target = rng.randrange(1, 1 << 22)
        if target not in present:
            present.add(target)
            added.append(target)
    edits = [(target, False) for target in old] + [(target, True) for target in added]
    rng.shuffle(edits)
    results = [run(args.output / f"shift-{shift}.sqlite", targets, edits, shift) for shift in (22, 16, 13)]
    atomic_json(args.output / "report.json", {
        "phase": "complete", "initial_degree": args.degree, "edits": len(edits), "seed": seed,
        "results": results, "provenance": capture(("evaluation/benchmark_graph_hub_blocks.py",
                                                  "runtime/graph_overlay_codec.py")),
    })


if __name__ == "__main__":
    main()
