"""Audit the full Wikidata graph and measure exact localized edits and path reuse."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import resource
from time import perf_counter_ns

import numpy as np

from evaluation.graph_edge_updates import subjects
from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from models.file_hash import file_sha256
from models.graph_codes import GraphCodes
from runtime.graph_overlay_codec import RECORD, decode_page
from runtime.mutable_graph import BASE_SOURCE, Edit, MutableGraph


def verify_base(exact, packed):
    check(exact.manifest["files"]["triples.tsv.gz"] == packed.manifest["files"]["triples.tsv.gz"],
          "exact and packed sources differ")
    for number, start in enumerate(range(0, len(exact.keys), packed.packed.page_size)):
        keys = packed.packed.page(number)
        check(np.array_equal(keys, exact.keys[start:start + len(keys)]), f"key mismatch in page {number}")
    for start in range(0, len(exact.offsets), 65536):
        positions = np.arange(start, min(start + 65536, len(exact.offsets)), dtype=np.uint32)
        check(np.array_equal(packed.offsets.read(positions), exact.offsets[start:start + len(positions)]),
              f"offset mismatch at {start}")
    for number, start in enumerate(range(0, len(exact.tails), packed.tails.page_size)):
        values = packed.tails.page(number)
        check(np.array_equal(values, exact.tails[start:start + len(values)]), f"target mismatch in page {number}")
    return {"rows": len(exact.keys), "offsets": len(exact.offsets), "edges": len(exact.tails)}


def paths(graph, questions, expected, *, remember=False, expect_cached=None):
    times = []
    for head in questions:
        start = perf_counter_ns()
        outcome = graph.reason(head, (19, 17), remember=remember)
        times.append(perf_counter_ns() - start)
        check(outcome["complete"] and outcome["targets"] == expected[head], f"wrong targets for Q{head}")
        if expect_cached is not None:
            check(outcome["cache_hit"] == expect_cached, f"wrong cache state for Q{head}")
        if expected[head]:
            (proof,) = outcome["proofs"]
            check(proof[0][0] == head and proof[0][2] == proof[1][0] and proof[1][2] == expected[head][0],
                  f"invalid witness for Q{head}")
    return quantiles(times)


def audit_edits(exact, packed, filename, identity, page_shift):
    _, by_location, controls = subjects(exact)
    affected = {int(head[1:]): [int(tail[1:]) for tail in values]
                for group in by_location.values() for head, values in group}
    unaffected = {int(head[1:]): [int(tail[1:]) for tail in values] for head, values in controls.items()}
    baseline = affected | unaffected
    updated = dict(baseline)
    transactions = []
    latencies = {}
    with MutableGraph(filename, base=packed, base_identity=identity, page_shift=page_shift) as graph:
        ids = graph.entity_ids(f"simulated-country:{i}" for i in range(len(by_location)))
        latencies["initial_path"] = paths(graph, baseline, baseline, remember=True, expect_cached=False)
        latencies["cached_path"] = paths(graph, baseline, baseline, expect_cached=True)
        for index, (city, group) in enumerate(by_location.items()):
            old, = exact.get((city, 17))
            replacement = ids[index]
            edits = [Edit(city, 17, old, BASE_SOURCE, False)]
            if index % 2 == 0:
                edits.append(Edit(city, 17, replacement, "simulated-confirmed-correction", True))
            event = f"city-edit-{index}"
            start = perf_counter_ns()
            receipt = graph.apply(event, edits)
            elapsed = perf_counter_ns() - start
            check(receipt["invalidated_queries"] == len(group), "incorrect dependent-query invalidation")
            check(receipt["shards_rewritten"] == 1, "a single subject edit rewrote unrelated shards")
            transactions.append({**receipt, "event": event, "subject": city, "elapsed_microseconds": elapsed / 1000})
            for head, _ in group:
                updated[int(head[1:])] = [replacement] if index % 2 == 0 else []
        latencies["edited_path"] = paths(graph, affected, updated, remember=True, expect_cached=False)
        latencies["unaffected_cached_path"] = paths(graph, unaffected, updated, expect_cached=True)
        blobs = [data for data, in graph.db.execute("SELECT data FROM graph_pages")]
        compressed_size = sum(map(len, blobs))
        plain_size = sum(RECORD.size * sum(map(len, decode_page(data).values())) for data in blobs)
    with MutableGraph(filename, base=packed, base_identity=identity, page_shift=page_shift) as graph:
        check(graph.entity_ids(f"simulated-country:{i}" for i in range(len(by_location))) == ids, "IDs changed at reopen")
        paths(graph, baseline, updated, expect_cached=True)
        revocation = Counter()
        for tx in reversed(transactions):
            receipt = graph.revoke(f'undo-{tx["event"]}', tx["event"])
            revocation.update({key: receipt[key] for key in ("invalidated_queries", "shards_rewritten", "compressed_bytes_written")})
        paths(graph, affected, baseline, expect_cached=False)
        paths(graph, unaffected, baseline, expect_cached=True)
        check(graph.db.execute("SELECT COUNT(*) FROM graph_pages").fetchone() == (0,), "rollback left a compressed delta")
    return {"dependent_paths_updated": len(affected), "control_paths_preserved": len(unaffected),
            "paths_empty_after_deletion": sum(not values for values in updated.values()), "reopened_exact": True,
            "rollback_exact": True, "transactions": transactions, "revocation": dict(revocation),
            "overlay_compressed_bytes": compressed_size, "overlay_plain_edge_bytes": plain_size,
            "database_bytes_with_history": filename.stat().st_size, "path_latency": latencies,
            "base_and_overlay_sha256": sha256((identity + file_sha256(filename)).encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", required=True, type=Path)
    parser.add_argument("--packed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--page-shift", type=int, default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter_ns()
    with GraphCodes(args.exact, exact_membership=True) as exact, GraphCodes(args.packed, packed_exact=True) as packed:
        identity = file_sha256(packed.directory / "manifest.json")
        base = verify_base(exact, packed)
        edits = audit_edits(exact, packed, args.output / "writes.sqlite", identity, args.page_shift)
        packed_bytes = sum((packed.directory / name).stat().st_size for name in packed.deployment_files)
    report = {"phase": "complete", "base": base, "packed_base_bytes": packed_bytes, "base_manifest_sha256": identity,
              "page_shift": args.page_shift, "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "elapsed_seconds": (perf_counter_ns() - start) / 1e9, **edits,
              "provenance": capture(("evaluation/benchmark_mutable_graph.py", "runtime/mutable_graph.py",
                                     "runtime/graph_overlay_codec.py",
                                     "models/graph_codes.py", "models/graph_degree_offsets.py", "models/graph_tail_pages.py"))}
    atomic_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
