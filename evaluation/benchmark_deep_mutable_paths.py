"""Measure transitive and typed traversal through long chains and alternate proofs."""

import argparse
from pathlib import Path
from time import perf_counter_ns
import tracemalloc

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from runtime.mutable_graph import Edit, MutableGraph, json_bytes


def expand(outcome, target_index):
    pointer = outcome["proof_roots"][target_index]
    path = []
    while pointer != -1:
        parent, *edge = outcome["proof_nodes"][pointer]
        check(-1 <= parent < pointer, "invalid shared witness predecessor")
        path.append(edge)
        pointer = parent
    return list(reversed(path))


def measure(graph, length, mode):
    options = {"transitive": True, "max_rows": length + 3, "max_edges": length + 3,
               "targets_only": mode == "targets_only", "shared_proofs": mode == "shared_proofs"}
    tracemalloc.start()
    try:
        started = perf_counter_ns()
        outcome = graph.reason(1, (1,), **options, remember=True)
        elapsed = (perf_counter_ns() - started) / 1e6
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    started = perf_counter_ns()
    hit = graph.reason(1, (1,), **options)
    hit_ms = (perf_counter_ns() - started) / 1e6
    check(hit == {**outcome, "cache_hit": True}, "cache did not restore its exact result")
    check(outcome["complete"] and outcome["targets"] == list(range(2, length + 3)), "transitive result is incomplete")
    if mode == "all_witnesses":
        check(outcome["proofs"][length - 1] == [[1, 1, length + 2], [length + 2, 1, length + 1]],
              "deep destination did not use the shortest witness")
        check(outcome["proofs"][length - 2] == [[head, 1, head + 1] for head in range(1, length)],
              "long branch witness differs from its source chain")
    stored_edges = sum(map(len, outcome["proofs"])) + len(outcome.get("proof_nodes", []))
    return outcome, {"targets": len(outcome["targets"]), "proof_edges_returned": stored_edges,
                     "result_bytes": len(json_bytes(outcome)), "peak_python_traced_bytes": peak,
                     "materialization_ms_with_tracing": elapsed, "cached_read_ms": hit_ms}


def run(path, length):
    relay = length + 2
    with MutableGraph(path, page_shift=8) as graph:
        graph.apply("chain", [Edit(head, 1, head + 1, "chain", True) for head in range(1, length + 1)])
        graph.apply("alternate", [Edit(1, 1, relay, "alternate", True),
                                  Edit(relay, 1, length + 1, "alternate", True)])
        _, compact = measure(graph, length, "targets_only")
        plain, evidence = measure(graph, length, "all_witnesses")
        packed, shared = measure(graph, length, "shared_proofs")
        check(len(packed["proof_roots"]) == len(plain["proofs"]), "shared witness count differs")
        for index, path in enumerate(plain["proofs"]):
            check(expand(packed, index) == path, "shared witness differs after expansion")
        # The last destination remains reachable after losing its shortest witness.
        receipt = graph.revoke("remove-shortcut", "alternate")
        check(receipt["invalidated_queries"] == 3, "one query variant kept a stale witness")
        outcome = graph.reason(1, (1,), transitive=True, max_rows=length + 3, max_edges=length + 3, remember=True)
        check(outcome["targets"][-1] == length + 1 and outcome["proofs"][-1][-1] == [length, 1, length + 1],
              "alternate path failed to support the conclusion")
        updated = graph.reason(1, (1,), transitive=True, max_rows=length + 3, max_edges=length + 3,
                               shared_proofs=True, remember=True)
        check(not updated["cache_hit"] and expand(updated, length - 1) == outcome["proofs"][-1],
              "shared proof did not switch to the surviving path")
        cut = length // 2
        graph.apply("cut", [Edit(cut, 1, cut + 1, "chain", False)])
        stopped = graph.reason(1, (1,), transitive=True, max_rows=length + 3, max_edges=length + 3, targets_only=True)
        check(stopped["targets"] == list(range(2, cut + 1)), "deletion left an unsupported downstream answer")
        graph.revoke("undo-cut", "cut")
        typed = graph.reason(1, (1,) * length, max_rows=length + 1, max_edges=length + 1)
        check(typed["targets"] == [length + 1] and len(typed["proofs"][0]) == length, "typed path was not restored")
    return {"chain_edges": length, "targets_only": compact, "all_witnesses": evidence,
            "shared_proofs": shared, "shared_expansion_exact": True,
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
