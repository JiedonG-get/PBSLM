"""Measure disk growth and check reversible reads on old and new ranges."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import random
from shutil import disk_usage
from time import monotonic, perf_counter_ns, sleep

from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from runtime.knowledge_shards import KnowledgeShards
from runtime.mutable_graph import Edit


def subject(shard, row):
    return (shard << 12) + row + 1


def populate(store, shard, count):
    store.apply(f"ingest-{shard}", [Edit(subject(shard, row), 1, row + 1, "synthetic corpus", True)
                                    for row in range(count)])


def verify(store, address, target):
    with store.snapshot() as view:
        check(view.row(address, 1) == (target,), "exact row differs")
        check(bool(view.sources(address, 1, target)), "source disappeared")
        return view.version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--seed", type=int, default=686537)
    parser.add_argument("--initial-shards", type=int, default=64)
    parser.add_argument("--rows", type=int, default=256)
    args = parser.parse_args()
    if args.seconds < 1 or args.initial_shards < 1 or not 1 <= args.rows <= 4096:
        parser.error("provide positive time and shard count, with at most 4,096 rows per range")
    args.output.mkdir(parents=True, exist_ok=False)
    store = KnowledgeShards(args.output / "store")
    start = monotonic()
    stages = []
    stages_at = {1, 8, args.initial_shards}
    for index in range(1, args.initial_shards + 1):
        if disk_usage(args.output).free < 4 << 30:
            raise RuntimeError("disk space fell below the benchmark reserve")
        populate(store, index, args.rows)
        if index in stages_at:
            probes = [subject(1, 0), subject(index, args.rows - 1)]
            for address, target in zip(probes, (1, args.rows), strict=True):
                verify(store, address, target)
            stages.append({"shards": index, "facts": args.rows * index, "bytes": sum(
                path.stat().st_size for path in store.directory.rglob("*.sqlite"))})
    rng = random.Random(args.seed)
    iterations = 0
    count = args.initial_shards
    updated = 0.
    times = []
    while True:
        if disk_usage(args.output).free < 4 << 30:
            raise RuntimeError("disk space fell below the benchmark reserve")
        if iterations and iterations % 240 == 0:
            count += 1
            populate(store, count, args.rows)
            verify(store, subject(1, 0), 1)
        shard = rng.randint(1, count)
        row = rng.randrange(args.rows)
        address = subject(shard, row)
        started = perf_counter_ns()
        verify(store, address, row + 1)
        times.append(perf_counter_ns() - started)
        token = f"revision-{iterations}"
        revised = rng.randrange(10000, 50000)
        edit = store.apply(token, (Edit(address, 1, row + 1, "synthetic corpus", False),
                                   Edit(address, 1, revised, "new report", True)))
        verify(store, address, revised)
        store.revoke(f"undo-{iterations}", edit)
        verify(store, address, row + 1)
        iterations += 1
        now = monotonic()
        complete = now - start >= args.seconds
        if complete or now >= updated:
            atomic_json(args.output / "progress.json", {
                "phase": "complete" if complete else "running", "elapsed_seconds": now - start,
                "required_seconds": args.seconds, "growth": stages, "shards": count,
                "retained_facts": args.rows * count, "edit_cycles": iterations, "exact_reads": 3 * iterations,
                "row_read_latency": quantiles(times), "available_disk_bytes": disk_usage(args.output).free,
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            })
            updated = now + 30
            times.clear()
        if complete:
            return
        sleep(min(.25, max(0, args.seconds - (now - start))))


if __name__ == "__main__":
    main()
