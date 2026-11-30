"""Compare compressed graph reads, edits, and reasoning with independent set operations."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import random
from shutil import disk_usage
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns

from runtime.graph_overlay_codec import RECORD, decode_page, encode_page
from runtime.mutable_graph import BASE_SOURCE, Edit, MutableGraph


SOURCES = (BASE_SOURCE, "reviewer-a", "reviewer-b")


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class Reference:
    """Replay independent source registers from the in-memory input history."""

    def __init__(self, base):
        self.base = base
        self.history = {}
        self.revoked = set()

    def row(self, subject, relation):
        key = subject, relation
        live = {(other, BASE_SOURCE): True for other in self.base.get(key, ())}
        for token, edits in self.history.items():
            if token in self.revoked:
                continue
            for edit in edits:
                if (edit.subject, edit.relation) == key:
                    live[(edit.target, edit.source)] = edit.present
        return tuple(sorted({target for (target, _), present in live.items() if present}))

    def path(self, subject, relations):
        positions = {subject}
        for relation in relations:
            positions = {target for prior in positions for target in self.row(prior, relation)}
        return sorted(positions)

    def transitive(self, subject, relation):
        reached = set()
        remaining = list(self.row(subject, relation))
        while remaining:
            target = remaining.pop()
            if target not in reached:
                reached.add(target)
                remaining.extend(self.row(target, relation))
        return sorted(reached)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def check_query(graph, reference, start, relations, transitive, counts, *, shared_proofs=False):
    expected = reference.transitive(start, relations[0]) if transitive else reference.path(start, relations)
    result = graph.reason(start, relations, transitive=transitive, remember=True)
    check(result["complete"] and result["targets"] == expected, "reasoning disagreed with the independent reference")
    for target, proof in zip(result["targets"], result["proofs"], strict=True):
        prior = start
        for head, relation, tail in proof:
            check(prior == head and tail in reference.row(head, relation), "proof contains an invalid edge")
            prior = tail
        check(prior == target, "proof did not reach the target")
        signature = tuple(edge[1] for edge in proof)
        check(signature == relations if not transitive else set(signature) == set(relations), "proof has wrong relations")
        counts["proofs_checked"] += 1
    reused = graph.reason(start, relations, transitive=transitive)
    check(reused["cache_hit"] and reused["proofs"] == result["proofs"], "materialized result did not round trip")
    counts.update(queries=1, cache_reads=1, cached_after_edits=int(result["cache_hit"]))
    if shared_proofs:
        packed = graph.reason(start, relations, transitive=transitive, shared_proofs=True, remember=True)
        check(packed["complete"] and packed["targets"] == expected, "shared witness result has incorrect targets")
        paths = []
        for index, (parent, *edge) in enumerate(packed["proof_nodes"]):
            check(-1 <= parent < index, "shared witness refers forward or has invalid parent")
            paths.append([*paths[parent], edge] if parent >= 0 else [edge])
        check([paths[index] for index in packed["proof_roots"]] == result["proofs"], "shared witness differs")
        cached = graph.reason(start, relations, transitive=transitive, shared_proofs=True)
        check(cached == {**packed, "cache_hit": True}, "shared witness failed its cache round trip")
        counts.update(shared_queries=1, shared_witnesses=len(expected))


def quantiles(values):
    ordered = sorted(values)
    return {f"p{p}_microseconds": ordered[(len(ordered) - 1) * p // 100] / 1000 for p in (50, 95, 99)}


def trial(output, seed, steps, page_shift, *, shared_proofs=False, target_block_rows=0):
    rng = random.Random(seed)
    nodes = tuple(1 + index * 71 for index in range(32))
    base = {(head, 1): (nodes[(index + 1) % len(nodes)],) for index, head in enumerate(nodes)}
    reference = Reference(base)
    counts = Counter()
    timings = []
    with TemporaryDirectory(prefix="mutable-graph-", dir=output) as temporary:
        filename = Path(temporary) / "graph.sqlite"
        for part in range(2):
            with MutableGraph(filename, base=base, base_identity="synthetic-ring-v1", page_shift=page_shift,
                              target_block_rows=target_block_rows) as graph:
                ids = graph.entity_ids(("station:north", "station:south"))
                if part == 0:
                    saved = ids
                check(ids == saved and graph.entity_name(ids[0]) == "station:north", "unstable persisted IDs")
                for turn in range(part * steps // 2, (part + 1) * steps // 2):
                    token = f"turn-{turn}"
                    current = [name for name in reference.history if name not in reference.revoked]
                    undo = rng.choice(current) if current and turn % 5 == 4 else None
                    if undo is not None:
                        before = perf_counter_ns()
                        receipt = graph.revoke(token, undo)
                        timings.append(perf_counter_ns() - before)
                        reference.revoked.add(undo)
                        replay = graph.revoke(token, undo)
                        counts["revocations"] += 1
                    else:
                        edits = {}
                        for _ in range(rng.randrange(1, 7)):
                            subject = rng.choice(nodes)
                            relation = rng.choice((1, 2))
                            target = rng.choice(base.get((subject, relation), nodes)) if turn % 3 == 0 else rng.choice(nodes)
                            edit = Edit(subject, relation, target, rng.choice(SOURCES), rng.choice((True, False)))
                            edits[edit.key()] = edit
                        batch = tuple(edits.values())
                        before = perf_counter_ns()
                        receipt = graph.apply(token, batch)
                        timings.append(perf_counter_ns() - before)
                        reference.history[token] = batch
                        replay = graph.apply(token, batch)
                        counts.update(edit_batches=1, source_edits=len(batch))
                    check(replay == {**receipt, "replayed": True}, "batch replay did not preserve the original receipt")
                    counts.update({key: receipt[key] for key in (
                        "shards_examined", "shards_rewritten", "compressed_bytes_written", "invalidated_queries")})
                    with graph.snapshot() as reader:
                        for node in (rng.choice(nodes), nodes[0]):
                            for relation in (1, 2):
                                check(reader.row(node, relation) == reference.row(node, relation), "row failed lossless read")
                                counts["rows_checked"] += 1
                    check_query(graph, reference, nodes[0], (1,) if turn % 7 == 0 else (1, 2), turn % 7 == 0, counts,
                                shared_proofs=shared_proofs)
                # Exhaustive check at the reopen boundary, alongside a byte-for-byte canonical overlay.
                with graph.snapshot() as reader:
                    for node in nodes:
                        for relation in (1, 2):
                            check(reader.row(node, relation) == reference.row(node, relation), "round-trip row mismatch")
                            counts["rows_checked"] += 1
                    for _, data in reader.db.execute("SELECT shard,data FROM graph_pages"):
                        decoded = decode_page(data)
                        check(encode_page(decoded) == data, "noncanonical shard")
                        counts["pages_checked"] += 1
                    if target_block_rows:
                        last = {}
                        for subject, relation, first, data in reader.db.execute(
                            "SELECT subject,relation,first,data FROM graph_target_pages ORDER BY subject,relation,first"
                        ):
                            rows = decode_page(data)
                            key = subject, relation
                            check(tuple(rows) == (key,) and 0 < len(rows[key]) <= target_block_rows,
                                  "invalid row in an ordered target block")
                            check(last.get(key, -1) < first <= min(rows[key]), "overlapping target blocks")
                            last[key] = max(rows[key])
                            check(encode_page(rows) == data, "noncanonical target block")
                            counts["target_blocks_checked"] += 1
        size = filename.stat().st_size
        with closing(MutableGraph(filename, base=base, base_identity="synthetic-ring-v1", page_shift=page_shift,
                                  target_block_rows=target_block_rows)) as graph:
            size_metrics = {"database_bytes": size, "overlay_bytes": 0, "overlay_raw_edge_bytes": 0}
            tables = ("graph_pages", "graph_target_pages") if target_block_rows else ("graph_pages",)
            for table in tables:
                for data, in graph.db.execute(f"SELECT data FROM {table}"):
                    size_metrics["overlay_bytes"] += len(data)
                    size_metrics["overlay_raw_edge_bytes"] += RECORD.size * sum(map(len, decode_page(data).values()))
    return {"counts": dict(counts), "latency": quantiles(timings), **size_metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=749921)
    parser.add_argument("--shared-proofs", action="store_true")
    parser.add_argument("--target-block-rows", type=int, default=0)
    args = parser.parse_args()
    if (args.seconds is not None and args.seconds < 1) or args.rounds < 1 or args.steps < 2 or args.steps % 2:
        parser.error("use a positive window/round count and an even number of steps")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    source_hashes = {}
    checkout = Path(__file__).resolve().parent.parent
    for path in ("evaluation/verify_mutable_graph.py", "runtime/mutable_graph.py", "runtime/graph_overlay_codec.py",
                 "runtime/graph_target_blocks.py"):
        with (checkout / path).open("rb") as handle:
            source_hashes[path] = file_digest(handle, "sha256").hexdigest()
    started = monotonic()
    updated = started
    round_number = 0
    record = {}
    while True:
        check(disk_usage(root).free >= 1 << 30, "not enough disk space to run writable graph trials")
        page_shift = (8, 10, 12)[round_number % 3]
        record = trial(root, args.seed + round_number, args.steps, page_shift, shared_proofs=args.shared_proofs,
                       target_block_rows=args.target_block_rows)
        counts.update(record["counts"])
        round_number += 1
        now = monotonic()
        elapsed = now - started
        done = elapsed >= args.seconds if args.seconds is not None else round_number >= args.rounds
        if done or round_number == 1 or now - updated >= 30:
            atomic_json(root / "progress.json", {"phase": "complete" if done else "running", "elapsed_seconds": elapsed,
                        "requested_seconds": args.seconds, "rounds": round_number, "steps_per_round": args.steps,
                        "first_seed": args.seed, "last_page_shift": page_shift, "target_block_rows": args.target_block_rows,
                        "totals": dict(counts), "last_round": record, "source_sha256": source_hashes,
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
            updated = now
        if done:
            break


if __name__ == "__main__":
    main()
