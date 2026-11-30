"""Measure incremental writes and exact paging for a high-degree knowledge address."""

import argparse
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter_ns

from evaluation.provenance import capture
from evaluation.verify_mutable_graph import atomic_json, check, quantiles
from runtime.knowledge_lm import fact_page, read_facts
from runtime.knowledge_shards import KnowledgeShards
from runtime.mutable_graph import Edit


SUBJECT = 4096
RELATION = 2
FIRST_TARGET = 100_000


def audit(directory, count, block_rows):
    store = KnowledgeShards(directory / "primary", target_block_rows=block_rows)
    store.add_volume(directory / "second", first_shard=1)
    for base in range(0, count, 4096):
        end = min(base + 4096, count)
        store.apply(f"write-{base}", [Edit(SUBJECT, RELATION, FIRST_TARGET + index, "catalog", True)
                                     for index in range(base, end)])
    served = read_facts(store, [(SUBJECT, RELATION)], max_facts=8)
    check(not served.complete and len(served.facts) == 8, "generation capacity should still be eight facts")
    cursor, seen = 0, 0
    content = sha256()
    while cursor is not None:
        page = fact_page(store, SUBJECT, RELATION, after=cursor, limit=256)
        for fact in page["facts"]:
            target = fact["edge"][-1]
            check(target == FIRST_TARGET + seen and fact["sources"] == ("catalog",), "page changed the exact fact")
            content.update(target.to_bytes(8, "little"))
            seen += 1
        cursor = page["next_after"]
    check(seen == count, "target paging lost a fact")
    timings, payloads, read_times = [], [], []
    randomizer = random.Random(971511)
    for index, target in enumerate(randomizer.sample(range(FIRST_TARGET, FIRST_TARGET + count), min(20, count))):
        started = perf_counter_ns()
        amended = store.apply(f"change-{index}", (Edit(SUBJECT, RELATION, target, "catalog", False),))
        timings.append(perf_counter_ns() - started)
        payloads.append(amended.receipt["compressed_bytes_written"])
        started = perf_counter_ns()
        page = fact_page(store, SUBJECT, RELATION, after=target - 1, limit=1)
        read_times.append(perf_counter_ns() - started)
        check(not page["facts"] or page["facts"][0]["edge"][-1] != target, "amended edge remained visible")
        store.revoke(f"restore-{index}", amended)
        restored = fact_page(store, SUBJECT, RELATION, after=target - 1, limit=1)
        check(restored["facts"][0]["edge"][-1] == target, "undo did not restore the page")
    return {"targets": count, "target_block_rows": block_rows, "exact_pages_sha256": content.hexdigest(),
            "sqlite_bytes": store.file(1).stat().st_size, "bytes_rewritten": max(payloads),
            "amendment": quantiles(timings), "single_target_page": quantiles(read_times)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", type=int, default=32_768)
    args = parser.parse_args()
    if args.targets < 9:
        parser.error("provide at least nine targets")
    args.output.mkdir(parents=True, exist_ok=False)
    results = [audit(args.output / str(block), args.targets, block) for block in (0, 512)]
    check(results[0]["exact_pages_sha256"] == results[1]["exact_pages_sha256"], "the block modes describe different facts")
    atomic_json(args.output / "report.json", {"phase": "complete", "results": results,
                "provenance": capture(("evaluation/knowledge_lm_hub.py", "runtime/knowledge_shards.py"))})


if __name__ == "__main__":
    main()
