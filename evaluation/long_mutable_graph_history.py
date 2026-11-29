"""Exercise one durable graph while edit history grows and active facts stay bounded."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
import random
from shutil import disk_usage
from time import monotonic, perf_counter_ns, sleep

from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from runtime.mutable_graph import Edit, MutableGraph


SOURCE = "history-benchmark"
ROWS = 256
STRIDE = 1024
SEED = 382813


def addresses(slot):
    start = 1 + STRIDE * slot
    return start, start + 1, start + 2, start + 3, start + 4


def format_query(graph, slot):
    start, _, _, _, _ = addresses(slot)
    return graph.reason(start, (1, 2), shared_proofs=True, remember=True)


def verify(graph, slot, changed, *, hit=None):
    start, relay, original, a, b = addresses(slot)
    expected = (original, a, b)[changed]
    result = format_query(graph, slot)
    check(result["complete"] and result["targets"] == [expected], "current graph history gave an incorrect answer")
    check(result["proof_nodes"] == [[-1, start, 1, relay], [0, relay, 2, expected]]
          and result["proof_roots"] == [1], "current graph history gave incorrect evidence")
    if hit is not None:
        check(result["cache_hit"] == hit, "cache reuse disagrees with the affected row")


def cycle(graph, count, slot, control):
    _, relay, original, a, b = addresses(slot)
    first, second, drop_first, drop_second = (f"{count}:{suffix}" for suffix in ("first", "second", "drop-first", "drop-second"))
    timings = []

    def time_write(operation, *args):
        start = perf_counter_ns()
        receipt = operation(*args)
        timings.append(perf_counter_ns() - start)
        check(receipt["shards_rewritten"] <= 1, "changed more than one compiled shard")

    verify(graph, slot, 0, hit=True)
    time_write(graph.apply, first, (Edit(relay, 2, original, SOURCE, False), Edit(relay, 2, a, SOURCE, True)))
    verify(graph, slot, 1, hit=False)
    time_write(graph.apply, second, (Edit(relay, 2, a, SOURCE, False), Edit(relay, 2, b, SOURCE, True),
                                    Edit(relay, 2, original, SOURCE, False)))
    verify(graph, slot, 2, hit=False)
    time_write(graph.revoke, drop_first, first)
    verify(graph, slot, 2, hit=False)
    time_write(graph.revoke, drop_second, second)
    verify(graph, slot, 0, hit=False)
    verify(graph, control, 0, hit=True)
    return timings


def start_graph(graph):
    edits = []
    for slot in range(ROWS):
        start, relay, original, _, _ = addresses(slot)
        edits.extend((Edit(start, 1, relay, SOURCE, True), Edit(relay, 2, original, SOURCE, True)))
    graph.apply("initial", edits)
    for slot in range(ROWS):
        verify(graph, slot, 0)


def disk_bytes(path):
    files = (path, path.with_name(f"{path.name}-wal"), path.with_name(f"{path.name}-shm"))
    return sum(file.stat().st_size for file in files if file.exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--cycles-per-second", type=float, default=3)
    args = parser.parse_args()
    if args.seconds < 1 or not 0 < args.cycles_per_second <= 20:
        parser.error("provide a positive time and a rate of up to 20 cycles per second")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "history.sqlite"
    with MutableGraph(path) as graph:
        start_graph(graph)
    hashes = {}
    checkout = Path(__file__).resolve().parent.parent
    for source in ("evaluation/long_mutable_graph_history.py", "runtime/mutable_graph.py", "runtime/graph_overlay_codec.py"):
        with (checkout / source).open("rb") as handle:
            hashes[source] = file_digest(handle, "sha256").hexdigest()

    rng = random.Random(SEED)
    started = monotonic()
    totals = Counter(queries=ROWS, writes=1)
    timings = []
    peak_bytes = 0
    while True:
        with MutableGraph(path) as graph:
            counts = Counter()
            for _ in range(180):
                if monotonic() - started >= args.seconds:
                    break
                if counts["cycles"] % 20 == 0:
                    size = disk_bytes(path)
                    check(size < 1 << 30 and disk_usage(path).free >= 4 << 30, "history storage reached the experiment budget")
                    peak_bytes = max(peak_bytes, size)
                slot = rng.randrange(ROWS)
                control = (slot + 1 + rng.randrange(ROWS - 1)) % ROWS
                timings.extend(cycle(graph, totals["cycles"] + counts["cycles"], slot, control))
                counts.update(cycles=1, writes=2, revocations=2, queries=6)
                next_at = started + (totals["cycles"] + counts["cycles"]) / args.cycles_per_second
                delay = min(next_at, started + args.seconds) - monotonic()
                if delay > 0:
                    sleep(delay)
            totals.update(counts)
            totals["reopens"] += 1
            for slot in range(ROWS):
                verify(graph, slot, 0, hit=True)
            totals["queries"] += ROWS
            check(graph.db.execute("PRAGMA quick_check").fetchone() == ("ok",), "durable graph consistency check failed")
            check(graph.version(graph.db) == totals["writes"] + totals["revocations"], "transaction history length differs")
            history_rows, = graph.db.execute("SELECT COUNT(*) FROM graph_history").fetchone()
            result_rows, = graph.db.execute("SELECT COUNT(*) FROM graph_results").fetchone()
            check(history_rows == 2 * ROWS + 5 * totals["cycles"], "durable edit history length differs")
            check(result_rows == ROWS, "cached result count did not stay bounded")
        elapsed = monotonic() - started
        done = elapsed >= args.seconds
        peak_bytes = max(peak_bytes, disk_bytes(path))
        atomic_json(args.output / "progress.json", {
            "phase": "complete" if done else "running", "elapsed_seconds": elapsed, "requested_seconds": args.seconds,
            "cycles_per_second": args.cycles_per_second, "active_edges": 2 * ROWS, "history_rows": history_rows,
            "cached_queries": result_rows, "totals": dict(totals), "maximum_observed_disk_bytes": peak_bytes,
            "closed_database_bytes": disk_bytes(path), "last_write_latency": quantiles(timings) if timings else None,
            "seed": SEED, "source_sha256": hashes, "updated_utc": datetime.now(timezone.utc).isoformat(),
        })
        timings.clear()
        if done:
            break


if __name__ == "__main__":
    main()
