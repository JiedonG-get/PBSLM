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
from runtime.mutable_graph import Edit, MutableGraph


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


def run_runtime(path, targets, edits, limit):
    timings = []
    rewritten = []
    expected = set(targets)
    options = {"target_block_rows": limit}
    with MutableGraph(path, **options) as graph:
        graph.apply("initial", [Edit(*ROW, target, "fixture", True) for target in targets])
        graph.reason(ROW[0], (ROW[1],), max_edges=len(targets) + 1, targets_only=True, remember=True)
        for number, (target, present) in enumerate(edits):
            wanted = Edit(*ROW, target, "fixture", present)
            started = perf_counter_ns()
            event = graph.apply(f"test-{number}", (wanted,))
            timings.append(perf_counter_ns() - started)
            rewritten.append(event["compressed_bytes_written"])
            if present:
                expected.add(target)
            else:
                expected.remove(target)
        probe = graph.reason(ROW[0], (ROW[1],), max_edges=len(targets) + 1, targets_only=True)
        check(probe["complete"] and not probe["cache_hit"] and probe["targets"] == sorted(expected),
              "hub edits did not invalidate their cached query")
    started = perf_counter_ns()
    with MutableGraph(path, **options) as graph, graph.snapshot() as view:
        check(view.row(*ROW) == tuple(sorted(expected)), "persistent runtime hub differs")
        block_bytes, = graph.db.execute("SELECT COALESCE(SUM(length(data)),0) FROM graph_pages").fetchone()
        if limit:
            count, size = graph.db.execute("SELECT COUNT(*), SUM(length(data)) FROM graph_target_pages").fetchone()
            check(count > 1, "runtime did not create ordered target blocks")
            block_bytes += size
    return {"target_block_rows": limit, "exact_targets": len(expected), "block_bytes": block_bytes,
            "database_bytes": path.stat().st_size, "rewrite_bytes_total": sum(rewritten),
            "rewrite_bytes_max": max(rewritten), "committed_edit_latency": quantiles(timings),
            "reopen_and_check_ms": (perf_counter_ns() - started) / 1e6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--degree", type=int, default=100000)
    parser.add_argument("--edit-count", type=int, default=256)
    parser.add_argument("--runtime", action="store_true")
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
    if args.runtime:
        results = [run_runtime(args.output / f"rows-{limit}.sqlite", targets, edits, limit) for limit in (0, 768, 2048)]
    else:
        results = [run(args.output / f"shift-{shift}.sqlite", targets, edits, shift) for shift in (22, 16, 13)]
    atomic_json(args.output / "report.json", {
        "phase": "complete", "initial_degree": args.degree, "edits": len(edits), "seed": seed, "runtime": args.runtime,
        "results": results, "provenance": capture(("evaluation/benchmark_graph_hub_blocks.py",
                                                  "runtime/graph_overlay_codec.py", "runtime/graph_target_blocks.py",
                                                  "runtime/mutable_graph.py")),
    })


if __name__ == "__main__":
    main()
