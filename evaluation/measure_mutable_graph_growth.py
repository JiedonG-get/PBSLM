"""Measure disk growth, localized updates, and snapshot isolation on a growing graph."""

import argparse
from collections import Counter
from pathlib import Path
import random
import resource
from shutil import disk_usage
from time import perf_counter_ns

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from runtime.graph_overlay_codec import RECORD, decode_page
from runtime.mutable_graph import Edit, MutableGraph


SOURCE = "synthetic-growth"
LAYERS = (4096, 32768, 262144)


def measure(graph, baseline, rng, count, label):
    probes = [rng.randrange(1, count) for _ in range(128)]
    before = {}
    before_times = []
    with graph.snapshot() as initial:
        for subject in probes:
            started = perf_counter_ns()
            before[subject] = initial.row(subject, 1)
            before_times.append(perf_counter_ns() - started)
            check(before[subject] == baseline[subject], "graph growth altered existing adjacency")
        edits = tuple(Edit(subject, 1, max(baseline[subject]) + count + 1, SOURCE, True) for subject in sorted(set(probes)))
        started = perf_counter_ns()
        receipt = graph.apply(f"growth-probe-{label}", edits)
        elapsed = (perf_counter_ns() - started) / 1000
        for subject in before:
            check(initial.row(subject, 1) == before[subject], "reader snapshot captured an uncommitted version")
        with graph.snapshot() as changed:
            check(changed.version == initial.version + 1, "update did not publish the next version")
            for edit in edits:
                expect = (*before[edit.subject], edit.target)
                check(changed.row(edit.subject, 1) == expect, "published graph row is wrong")
                check(changed.sources(edit.subject, 1, edit.target) == (SOURCE,), "source record failed round-trip")
        graph.revoke(f"retract-probe-{label}", f"growth-probe-{label}")
        with graph.snapshot() as restored:
            for subject in before:
                check(restored.row(subject, 1) == before[subject], "revocation did not restore an active row")
    return {"random_row_latency": quantiles(before_times), "snapshot_checks": 3 * len(before),
            "write_microseconds": elapsed, "edit_receipt": receipt}


def configuration(root, shift, layers):
    filename = root / f"shift-{shift}.sqlite"
    rng = random.Random(740791)
    reference = {}
    metrics = []
    prior = 0
    for count in layers:
        written = Counter()
        started = perf_counter_ns()
        with MutableGraph(filename, page_shift=shift) as graph:
            for first in range(prior + 1, count + 1, 1536):
                edits = []
                for subject in range(first, min(first + 1536, count + 1)):
                    # Mixed locality. The first two links are nearby and the third varies independently.
                    neighbors = tuple(sorted({subject + 1, subject + 17, rng.randrange(1, 1 << 24)}))
                    reference[subject] = neighbors
                    edits.extend(Edit(subject, 1, target, SOURCE, True) for target in neighbors)
                receipt = graph.apply(f"ingest-{first}", edits)
                written.update(edges=len(edits), transactions=1, shards_rewritten=receipt["shards_rewritten"],
                               compressed_bytes_written=receipt["compressed_bytes_written"])
            ingest_seconds = (perf_counter_ns() - started) / 1e9
            timing = measure(graph, reference, rng, count, count)
            metrics.append({"subjects": count, "active_edges": sum(map(len, reference.values())),
                            "ingest_seconds": ingest_seconds, "ingest": dict(written), **timing})
            db = graph.db
            page_count, = db.execute("PRAGMA page_count").fetchone()
            freelist, = db.execute("PRAGMA freelist_count").fetchone()
            page_size, = db.execute("PRAGMA page_size").fetchone()
            compressed, = db.execute("SELECT SUM(length(data)) FROM graph_pages").fetchone()
            metrics[-1].update(sqlite_allocated_bytes=page_count * page_size,
                               sqlite_used_bytes=(page_count - freelist) * page_size, compressed_adjacency_bytes=compressed)
        prior = count
        check(disk_usage(root).free > 1 << 30, "writable graph growth exhausted available disk")
    with MutableGraph(filename, page_shift=shift) as graph:
        count = 0
        with graph.snapshot() as snap:
            for _, blob in snap.db.execute("SELECT shard,data FROM graph_pages"):
                for (subject, relation), patch in decode_page(blob).items():
                    check(relation == 1 and all(patch.values()) and tuple(sorted(patch)) == reference[subject],
                          "exhaustive persisted adjacency comparison failed")
                    count += 1
        check(count == len(reference), "one or more adjacency rows are missing")
    return {"page_shift": shift, "stages": metrics, "exact_rows_reconstructed": count,
            "fixed_width_overlay_reference_bytes": metrics[-1]["active_edges"] * RECORD.size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    parser.add_argument("--shifts", type=int, nargs="+", default=(8, 10, 12))
    args = parser.parse_args()
    if args.layers[0] < 2 or sorted(set(args.layers)) != list(args.layers):
        parser.error("use strictly increasing layers with at least two subjects")
    args.output.mkdir(parents=True, exist_ok=False)
    configurations = []
    for shift in args.shifts:
        measurements = configuration(args.output, shift, args.layers)
        configurations.append(measurements)
        print(f"Verified {measurements['exact_rows_reconstructed']} rows at shift {shift}", flush=True)
    atomic_json(args.output / "report.json", {"phase": "complete", "configurations": configurations,
                "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "provenance": capture(("evaluation/measure_mutable_graph_growth.py", "runtime/mutable_graph.py",
                                       "runtime/graph_overlay_codec.py"))})


if __name__ == "__main__":
    main()
