"""Check graph transactions after interruption at deterministic SQLite boundaries."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check
from runtime.mutable_graph import Edit, MutableGraph


CRASH = 67
BOUNDARIES = ("before_source_write", "before_page_write", "before_commit", "after_commit")
PATCH = (Edit(2, 2, 3, "source", False), Edit(2, 2, 4, "source", True))


def mutate(graph, action):
    if action == "apply":
        return graph.apply("change", PATCH)
    return graph.revoke("undo", "change")


def crash_at(statement, boundary):
    if boundary == "before_source_write":
        return statement.startswith("INSERT OR REPLACE INTO graph_sources")
    if boundary == "before_page_write":
        return statement.startswith("INSERT OR REPLACE INTO graph_pages")
    if boundary == "before_commit":
        return statement == "COMMIT"
    return False


def worker(path, action, boundary):
    with MutableGraph(path) as graph:
        def trace(query):
            if crash_at(query, boundary):
                os._exit(CRASH)

        graph.db.set_trace_callback(trace)
        mutate(graph, action)
        if boundary == "after_commit":
            os._exit(CRASH)
    raise AssertionError(f"worker did not reach {boundary}")


def verify(graph, target, *, hit=None):
    result = graph.reason(1, (1, 2), shared_proofs=True, remember=True)
    check(result["complete"] and result["targets"] == [target], "crash changed the exact graph result")
    check(result["proof_nodes"] == [[-1, 1, 1, 2], [0, 2, 2, target]], "crash left an incorrect path witness")
    if hit is not None:
        check(result["cache_hit"] == hit, "crash left a stale or invalidated cache")
    with graph.snapshot() as view:
        check(view.row(2, 2) == (target,), "crash left a partial adjacency")
        check(view.sources(2, 2, target) == ("source",), "crash left incorrect provenance")
        opposite = 3 if target == 4 else 4
        check(view.sources(2, 2, opposite) == (), "crash retained the withdrawn source")
    return result


def trial(path, action, boundary):
    with MutableGraph(path) as graph:
        graph.apply("initial", (Edit(1, 1, 2, "source", True), Edit(2, 2, 3, "source", True)))
        if action == "revoke":
            graph.apply("change", PATCH)
        initial, changed = (3, 4) if action == "apply" else (4, 3)
        before = verify(graph, initial)
    child = subprocess.run([sys.executable, "-B", "-m", "evaluation.benchmark_graph_crash_recovery",
                            "--worker", str(path), action, boundary], capture_output=True, text=True, timeout=30)
    check(child.returncode == CRASH, f"crash simulation failed at {boundary}: {child.stderr}")
    committed = boundary == "after_commit"
    with MutableGraph(path) as graph:
        check(graph.db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "reopen failed integrity check")
        after = verify(graph, changed if committed else initial, hit=not committed)
        check(after["version"] == before["version"] + int(committed), "unexpected recovered graph version")
        retry = mutate(graph, action)
        check(retry["replayed"] == committed and retry["version"] == before["version"] + 1,
              "retry did not converge on exactly one edit")
        verify(graph, changed)
        check(mutate(graph, action) == {**retry, "replayed": True}, "second retry changed the recovered edit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        path, action, boundary = args.worker
        worker(Path(path), action, boundary)
        return
    if args.output is None or args.rounds < 1:
        parser.error("provide an output path and positive round count")
    args.output.mkdir(parents=True, exist_ok=False)
    totals = Counter()
    for _ in range(args.rounds):
        for action in ("apply", "revoke"):
            for boundary in BOUNDARIES:
                with TemporaryDirectory(dir=args.output) as working:
                    trial(Path(working) / "crash.sqlite", action, boundary)
                totals[f"{action}:{boundary}"] += 1
    atomic_json(args.output / "report.json", {"phase": "complete", "trials": sum(totals.values()),
                "boundaries": dict(totals), "provenance": capture((
                    "evaluation/benchmark_graph_crash_recovery.py", "runtime/mutable_graph.py"))})


if __name__ == "__main__":
    main()
