"""Measure transitive and typed traversal through long chains and alternate proofs."""

import argparse
from pathlib import Path
from time import perf_counter_ns
import tracemalloc

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from runtime.mutable_graph import Edit, MutableGraph, json_bytes


def measure(graph, length, targets_only):
    tracemalloc.start()
    try:
        started = perf_counter_ns()
        outcome = graph.reason(1, (1,), transitive=True, max_rows=length + 3,
                               max_edges=length + 3, targets_only=targets_only, remember=True)
        elapsed = (perf_counter_ns() - started) / 1e6
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    started = perf_counter_ns()
    hit = graph.reason(1, (1,), transitive=True, max_rows=length + 3,
                       max_edges=length + 3, targets_only=targets_only)
    hit_ms = (perf_counter_ns() - started) / 1e6
    check(hit["cache_hit"] and outcome["targets"] == hit["targets"], "cache did not restore its exact targets")
    check(outcome["complete"] and outcome["targets"] == list(range(2, length + 3)), "transitive result is incomplete")
    if not targets_only:
        check(outcome["proofs"][length - 1] == [[1, 1, length + 2], [length + 2, 1, length + 1]],
              "deep destination did not use the shortest witness")
        check(outcome["proofs"][length - 2] == [[head, 1, head + 1] for head in range(1, length)],
              "long branch witness differs from its source chain")
    return {"targets": len(outcome["targets"]), "proof_edges_returned": sum(map(len, outcome["proofs"])),
            "result_bytes": len(json_bytes(outcome)), "peak_python_traced_bytes": peak,
            "materialization_ms_with_tracing": elapsed, "cached_read_ms": hit_ms}


def run(path, length):
    relay = length + 2
    with MutableGraph(path, page_shift=8) as graph:
        graph.apply("chain", [Edit(head, 1, head + 1, "chain", True) for head in range(1, length + 1)])
        graph.apply("alternate", [Edit(1, 1, relay, "alternate", True),
                                  Edit(relay, 1, length + 1, "alternate", True)])
        compact = measure(graph, length, True)
        evidence = measure(graph, length, False)
        # The last destination remains reachable after losing its shortest witness.
        receipt = graph.revoke("remove-shortcut", "alternate")
        check(receipt["invalidated_queries"] == 2, "one query variant kept a stale witness")
        outcome = graph.reason(1, (1,), transitive=True, max_rows=length + 3, max_edges=length + 3, remember=True)
        check(outcome["targets"][-1] == length + 1 and outcome["proofs"][-1][-1] == [length, 1, length + 1],
              "alternate path failed to support the conclusion")
        cut = length // 2
        graph.apply("cut", [Edit(cut, 1, cut + 1, "chain", False)])
        stopped = graph.reason(1, (1,), transitive=True, max_rows=length + 3, max_edges=length + 3, targets_only=True)
        check(stopped["targets"] == list(range(2, cut + 1)), "deletion left an unsupported downstream answer")
        graph.revoke("undo-cut", "cut")
        typed = graph.reason(1, (1,) * length, max_rows=length + 1, max_edges=length + 1)
        check(typed["targets"] == [length + 1] and len(typed["proofs"][0]) == length, "typed path was not restored")
    return {"chain_edges": length, "targets_only": compact, "all_witnesses": evidence,
            "alternate_proof_verified": True, "cut_and_restore_exact": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=(32, 128, 512))
    args = parser.parse_args()
    if min(args.lengths) < 3:
        parser.error("use chain lengths of at least three")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [run(args.output / f"chain-{length}.sqlite", length) for length in args.lengths]
    atomic_json(args.output / "report.json", {"phase": "complete", "rows": rows,
                "provenance": capture(("evaluation/benchmark_deep_mutable_paths.py", "runtime/mutable_graph.py"))})


if __name__ == "__main__":
    main()
